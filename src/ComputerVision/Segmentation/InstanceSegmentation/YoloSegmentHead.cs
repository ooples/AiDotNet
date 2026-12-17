using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ModelLoading;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;

/// <summary>
/// The ultralytics YOLO instance-segmentation head (<c>Segment</c> and YOLO26's <c>Segment26</c>, in
/// ultralytics/nn/modules/head.py): the decoupled detection head of <c>Detect</c> plus a per-anchor mask-coefficient
/// branch (<c>cv4</c>) and a prototype network (<c>Proto</c> / <c>Proto26</c>), the YOLACT design (Bolya et al. 2019)
/// in which each instance's mask is <c>sigmoid(coefficients · prototypes)</c>.
/// </summary>
/// <remarks>
/// <para>For each pyramid level (strides 8, 16, 32) the head has three branches:</para>
/// <list type="bullet">
/// <item><c>cv2</c>, boxes: <c>Conv(c2, 3), Conv(c2, 3), Conv2d(4 · reg_max, 1)</c>, <c>c2 = max(16, ch0 / 4, 4 · reg_max)</c>.</item>
/// <item><c>cv3</c>, classes: <c>Conv(c3, 3), Conv(c3, 3), Conv2d(nc, 1)</c> for YOLOv8/v9 (ultralytics' "legacy" head),
/// and <c>DWConv(x, 3), Conv(c3, 1), DWConv(c3, 3), Conv(c3, 1), Conv2d(nc, 1)</c> from YOLO11 on;
/// <c>c3 = max(ch0, min(nc, 100))</c>.</item>
/// <item><c>cv4</c>, mask coefficients: <c>Conv(c4, 3), Conv(c4, 3), Conv2d(nm, 1)</c>, <c>c4 = max(ch0 / 4, nm)</c>.</item>
/// </list>
/// <para>The output is the tensor ultralytics' <c>Segment._inference</c> returns, <c>[B, 4 + nc + nm, A]</c> over the
/// <c>A</c> anchors of all levels: boxes decoded with the distribution focal loss integral (<c>reg_max</c> bins), as
/// centre-size (<c>xywh</c>) or, for the end-to-end YOLO26 head, corners (<c>xyxy</c>), in input pixels; then the
/// sigmoid class scores; then the raw mask coefficients. YOLO26 is end-to-end: its inference branches are the
/// one-to-one copies (<c>one2one_cv2/cv3/cv4</c>) and <c>reg_max</c> is 1. Its one-to-many branches and the
/// <c>Proto26</c> semantic head are training-only auxiliaries and are not built here.</para>
/// </remarks>
internal sealed class YoloSegmentHead<T>
{
    private static readonly int[] LevelStrides = { 8, 16, 32 };
    private readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();
    private readonly int _numClasses;
    private readonly int _numMasks;
    private readonly int _regMax;
    private readonly bool _endToEnd;
    private readonly List<LayerBase<T>[]> _box = new();
    private readonly List<LayerBase<T>[]> _cls = new();
    private readonly List<LayerBase<T>[]> _mask = new();
    private readonly List<YoloConv<T>> _protoRefine = new();
    private readonly YoloConv<T>? _protoFuse;
    private readonly YoloConv<T> _protoCv1;
    private readonly DeconvolutionalLayer<T> _protoUpsample;
    private readonly YoloConv<T> _protoCv2;
    private readonly YoloConv<T> _protoCv3;

    /// <summary>Builds the head and appends every layer it owns to <paramref name="layers"/>.</summary>
    /// <param name="levelChannels">The widths of the P3, P4 and P5 maps the neck hands the head.</param>
    /// <param name="numClasses">Classes (<c>nc</c>).</param>
    /// <param name="numMasks">Mask coefficients per anchor and prototypes (<c>nm</c>, 32 in every ultralytics model).</param>
    /// <param name="prototypeWidth">The prototype network's width (<c>npr</c> after scaling).</param>
    /// <param name="regMax">Distribution bins per box side (16; 1 for YOLO26).</param>
    /// <param name="legacyClassBranch">True for the YOLOv8/v9 class branch, false for the depth-wise one.</param>
    /// <param name="endToEnd">True for YOLO26: one-to-one branches, corner boxes and the fused <c>Proto26</c>.</param>
    /// <param name="layers">Receives the head's layers, in order.</param>
    internal YoloSegmentHead(int[] levelChannels, int numClasses, int numMasks, int prototypeWidth, int regMax,
        bool legacyClassBranch, bool endToEnd, List<LayerBase<T>> layers)
    {
        if (levelChannels is null || levelChannels.Length != LevelStrides.Length)
            throw new ArgumentException("The head reads exactly the P3, P4 and P5 maps.", nameof(levelChannels));
        if (numClasses <= 0) throw new ArgumentOutOfRangeException(nameof(numClasses));
        if (numMasks <= 0) throw new ArgumentOutOfRangeException(nameof(numMasks));
        if (regMax <= 0) throw new ArgumentOutOfRangeException(nameof(regMax));
        _numClasses = numClasses;
        _numMasks = numMasks;
        _regMax = regMax;
        _endToEnd = endToEnd;
        int ch0 = levelChannels[0];
        int c2 = Math.Max(16, Math.Max(ch0 / 4, 4 * regMax));
        int c3 = Math.Max(ch0, Math.Min(numClasses, 100));
        int c4 = Math.Max(ch0 / 4, numMasks);
        IActivationFunction<T>? linear = null;
        ConvolutionalLayer<T> Output(int channels) => new(channels, 1, 1, 0, linear, initializationStrategy: null,
            nonlinearityForInit: null, groups: 1, biasMode: BiasMode.Always);

        foreach (int x in levelChannels)
        {
            _box.Add(new LayerBase<T>[] { new YoloConv<T>(c2, 3), new YoloConv<T>(c2, 3), Output(4 * regMax) });
            _cls.Add(legacyClassBranch
                ? new LayerBase<T>[] { new YoloConv<T>(c3, 3), new YoloConv<T>(c3, 3), Output(numClasses) }
                : new LayerBase<T>[]
                {
                    new YoloConv<T>(x, 3, groups: x), new YoloConv<T>(c3, 1),
                    new YoloConv<T>(c3, 3, groups: c3), new YoloConv<T>(c3, 1), Output(numClasses),
                });
            _mask.Add(new LayerBase<T>[] { new YoloConv<T>(c4, 3), new YoloConv<T>(c4, 3), Output(numMasks) });
        }
        for (int level = 0; level < levelChannels.Length; level++)
        {
            layers.AddRange(_box[level]);
            layers.AddRange(_cls[level]);
            layers.AddRange(_mask[level]);
        }

        if (endToEnd)
        {
            // Proto26: 1x1 refinements of P4 and P5 to P3's width, upsampled and summed into P3, then a 3x3 fusion.
            for (int level = 1; level < levelChannels.Length; level++) _protoRefine.Add(new YoloConv<T>(ch0, 1));
            _protoFuse = new YoloConv<T>(prototypeWidth, 3);
            layers.AddRange(_protoRefine);
            layers.Add(_protoFuse);
        }
        _protoCv1 = new YoloConv<T>(prototypeWidth, 3);
        _protoUpsample = new DeconvolutionalLayer<T>(prototypeWidth, 2, 2, 0, new IdentityActivation<T>());
        _protoCv2 = new YoloConv<T>(prototypeWidth, 3);
        _protoCv3 = new YoloConv<T>(numMasks, 1);
        layers.Add(_protoCv1);
        layers.Add(_protoUpsample);
        layers.Add(_protoCv2);
        layers.Add(_protoCv3);
    }

    /// <summary>Channels of the decoded output: four box values, the class scores and the mask coefficients.</summary>
    internal int OutputChannels => 4 + _numClasses + _numMasks;

    /// <summary>Runs the head on <c>[P3, P4, P5]</c>; returns the decoded predictions and the prototypes.</summary>
    internal (Tensor<T> Predictions, Tensor<T> Prototypes) Forward(IReadOnlyList<Tensor<T>> features)
    {
        if (features is null || features.Count != LevelStrides.Length)
            throw new ArgumentException("The head reads exactly the P3, P4 and P5 maps.", nameof(features));
        var engine = AiDotNetEngine.Current;
        int batch = features[0].Shape[0];
        var boxes = new Tensor<T>[features.Count];
        var scores = new Tensor<T>[features.Count];
        var coefficients = new Tensor<T>[features.Count];
        for (int level = 0; level < features.Count; level++)
        {
            int cells = features[level].Shape[2] * features[level].Shape[3];
            boxes[level] = engine.Reshape(Run(_box[level], features[level]), new[] { batch, 4 * _regMax, cells });
            scores[level] = engine.Reshape(Run(_cls[level], features[level]), new[] { batch, _numClasses, cells });
            coefficients[level] = engine.Reshape(Run(_mask[level], features[level]), new[] { batch, _numMasks, cells });
        }
        var distances = Integral(engine.TensorConcatenate(boxes, axis: 2), batch);
        var decoded = DecodeBoxes(distances, features, batch);
        var predictions = engine.TensorConcatenate(new[]
        {
            decoded,
            engine.TensorSigmoid(engine.TensorConcatenate(scores, axis: 2)),
            engine.TensorConcatenate(coefficients, axis: 2),
        }, axis: 1);
        return (predictions, Prototypes(features));
    }

    private static Tensor<T> Run(LayerBase<T>[] branch, Tensor<T> x)
    {
        foreach (var layer in branch) x = layer.Forward(x);
        return x;
    }

    // DFL: softmax over each side's reg_max bins, then the expected bin index. With one bin the value is the distance.
    private Tensor<T> Integral(Tensor<T> raw, int batch)
    {
        if (_regMax == 1) return raw;
        var engine = AiDotNetEngine.Current;
        int anchors = raw.Shape[2];
        var shape = new[] { batch, 4, _regMax, anchors };
        var probabilities = engine.Softmax(engine.Reshape(raw, shape), axis: 2);
        var binTensor = new Tensor<T>(new[] { 1, 1, _regMax, 1 }, new Vector<T>(Typed(Enumerable.Range(0, _regMax).Select(i => (float)i).ToArray())));
        return engine.ReduceSum(engine.TensorMultiply(probabilities, engine.TensorBroadcastTo(binTensor, shape)), new[] { 2 }, keepDims: false);
    }

    // dist2bbox: corners anchor -/+ (left, top) / (right, bottom), as centre-size unless end-to-end, times the stride.
    private Tensor<T> DecodeBoxes(Tensor<T> distances, IReadOnlyList<Tensor<T>> features, int batch)
    {
        var engine = AiDotNetEngine.Current;
        int anchors = distances.Shape[2];
        // Cell centres and strides are small integers and halves: exact in single precision.
        var points = new float[2 * anchors];
        var strides = new float[anchors];
        int a = 0;
        for (int level = 0; level < features.Count; level++)
        {
            int h = features[level].Shape[2], w = features[level].Shape[3];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++, a++)
                {
                    points[a] = x + 0.5f;
                    points[anchors + a] = y + 0.5f;
                    strides[a] = LevelStrides[level];
                }
        }
        var pairShape = new[] { batch, 2, anchors };
        var anchorPoints = engine.TensorBroadcastTo(new Tensor<T>(new[] { 1, 2, anchors }, new Vector<T>(Typed(points))), pairShape);
        var leftTop = engine.TensorSlice(distances, new[] { 0, 0, 0 }, pairShape);
        var rightBottom = engine.TensorSlice(distances, new[] { 0, 2, 0 }, pairShape);
        var topLeft = engine.TensorSubtract(anchorPoints, leftTop);
        var bottomRight = engine.TensorAdd(anchorPoints, rightBottom);
        var boxes = _endToEnd
            ? engine.TensorConcatenate(new[] { topLeft, bottomRight }, axis: 1)
            : engine.TensorConcatenate(new[]
            {
                engine.TensorMultiplyScalar(engine.TensorAdd(topLeft, bottomRight), _numOps.FromDouble(0.5)),
                engine.TensorSubtract(bottomRight, topLeft),
            }, axis: 1);
        var strideTensor = engine.TensorBroadcastTo(new Tensor<T>(new[] { 1, 1, anchors }, new Vector<T>(Typed(strides))), new[] { batch, 4, anchors });
        return engine.TensorMultiply(boxes, strideTensor);
    }

    private T[] Typed(float[] values)
    {
        var typed = new T[values.Length];
        _numOps.FromFloatSpan(values, typed);
        return typed;
    }

    private Tensor<T> Prototypes(IReadOnlyList<Tensor<T>> features)
    {
        var x = features[0];
        if (_protoFuse is not null)
        {
            var engine = AiDotNetEngine.Current;
            for (int i = 0; i < _protoRefine.Count; i++)
                x = engine.TensorAdd(x, CvTensorOps<T>.ResizeNearest(_protoRefine[i].Forward(features[i + 1]), x.Shape[2], x.Shape[3]));
            x = _protoFuse.Forward(x);
        }
        return _protoCv3.Forward(_protoCv2.Forward(_protoUpsample.Forward(_protoCv1.Forward(x))));
    }

    /// <summary>
    /// Detect.bias_init: box biases 2.0 and class biases <c>log(5 / nc / (640 / stride)²)</c>, a prior of about
    /// 0.01 objects per cell. Call once the layers are materialized.
    /// </summary>
    internal void InitializeBiases()
    {
        for (int level = 0; level < LevelStrides.Length; level++)
        {
            Fill(((ConvolutionalLayer<T>)_box[level][^1]).GetBiases(), 2.0);
            double cells = 640.0 / LevelStrides[level];
            Fill(((ConvolutionalLayer<T>)_cls[level][^1]).GetBiases(), Math.Log(5.0 / _numClasses / (cells * cells)));
        }
    }

    private void Fill(Tensor<T>? bias, double value)
    {
        if (bias is null) return;
        bias.Fill(_numOps.FromDouble(value));
        AiDotNetEngine.Current.InvalidatePersistentTensor(bias);
    }

    /// <summary>
    /// Loads the head from an ultralytics state dict under <paramref name="prefix"/> (for example <c>model.22</c>).
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        string box = _endToEnd ? "one2one_cv2" : "cv2", cls = _endToEnd ? "one2one_cv3" : "cv3", mask = _endToEnd ? "one2one_cv4" : "cv4";
        for (int level = 0; level < LevelStrides.Length; level++)
        {
            LoadBranch(source, $"{prefix}.{box}.{level}", _box[level], new[] { ".0", ".1", ".2" });
            LoadBranch(source, $"{prefix}.{cls}.{level}", _cls[level], _cls[level].Length == 3
                ? new[] { ".0", ".1", ".2" }
                : new[] { ".0.0", ".0.1", ".1.0", ".1.1", ".2" });
            LoadBranch(source, $"{prefix}.{mask}.{level}", _mask[level], new[] { ".0", ".1", ".2" });
        }
        string proto = prefix + ".proto";
        for (int i = 0; i < _protoRefine.Count; i++) _protoRefine[i].LoadTorchWeights(source, $"{proto}.feat_refine.{i}");
        _protoFuse?.LoadTorchWeights(source, proto + ".feat_fuse");
        _protoCv1.LoadTorchWeights(source, proto + ".cv1");
        YoloTorchWeights.ConvTranspose2d(source, _protoUpsample, proto + ".upsample");
        _protoCv2.LoadTorchWeights(source, proto + ".cv2");
        _protoCv3.LoadTorchWeights(source, proto + ".cv3");
    }

    private static void LoadBranch(TorchTensorSource source, string prefix, LayerBase<T>[] branch, string[] names)
    {
        for (int i = 0; i < branch.Length; i++)
        {
            switch (branch[i])
            {
                case YoloConv<T> conv: conv.LoadTorchWeights(source, prefix + names[i]); break;
                case ConvolutionalLayer<T> output: YoloTorchWeights.Conv2d(source, output, prefix + names[i]); break;
                default: throw new InvalidOperationException($"Unexpected {branch[i].GetType().Name} in a YOLO head branch.");
            }
        }
    }
}
