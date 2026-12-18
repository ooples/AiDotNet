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
/// <c>Proto26</c> semantic head (<c>semseg</c>) are training-only auxiliaries: <see cref="ForwardTraining"/> runs them,
/// inference does not.</para>
/// </remarks>
internal sealed class YoloSegmentHead<T>
{
    private static readonly int[] LevelStrides = { 8, 16, 32 };
    private readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();
    private readonly int _numClasses;
    private readonly int _numMasks;
    private readonly int _regMax;
    private readonly bool _endToEnd;
    // One-to-many branches (cv2, cv3, cv4): the inference head, except for YOLO26 where they only train.
    private readonly List<LayerBase<T>[]> _box = new();
    private readonly List<LayerBase<T>[]> _cls = new();
    private readonly List<LayerBase<T>[]> _mask = new();
    // YOLO26's one-to-one branches (one2one_cv2/cv3/cv4): its inference head.
    private readonly List<LayerBase<T>[]> _box1 = new();
    private readonly List<LayerBase<T>[]> _cls1 = new();
    private readonly List<LayerBase<T>[]> _mask1 = new();
    // Proto26.semseg: Conv(ch0, c_, 3), Conv(c_, c_, 3), Conv2d(c_, nc, 1) on the fused P3 map; training only.
    private readonly LayerBase<T>[] _semantic = Array.Empty<LayerBase<T>>();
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

        void AddBranches(List<LayerBase<T>[]> box, List<LayerBase<T>[]> cls, List<LayerBase<T>[]> mask)
        {
            foreach (int x in levelChannels)
            {
                box.Add(new LayerBase<T>[] { new YoloConv<T>(c2, 3), new YoloConv<T>(c2, 3), Output(4 * regMax) });
                cls.Add(legacyClassBranch
                    ? new LayerBase<T>[] { new YoloConv<T>(c3, 3), new YoloConv<T>(c3, 3), Output(numClasses) }
                    : new LayerBase<T>[]
                    {
                        new YoloConv<T>(x, 3, groups: x), new YoloConv<T>(c3, 1),
                        new YoloConv<T>(c3, 3, groups: c3), new YoloConv<T>(c3, 1), Output(numClasses),
                    });
                mask.Add(new LayerBase<T>[] { new YoloConv<T>(c4, 3), new YoloConv<T>(c4, 3), Output(numMasks) });
            }
            for (int level = 0; level < levelChannels.Length; level++)
            {
                layers.AddRange(box[level]);
                layers.AddRange(cls[level]);
                layers.AddRange(mask[level]);
            }
        }

        AddBranches(_box, _cls, _mask);
        if (endToEnd) AddBranches(_box1, _cls1, _mask1);

        if (endToEnd)
        {
            // Proto26: 1x1 refinements of P4 and P5 to P3's width, upsampled and summed into P3, then a 3x3 fusion.
            for (int level = 1; level < levelChannels.Length; level++) _protoRefine.Add(new YoloConv<T>(ch0, 1));
            _protoFuse = new YoloConv<T>(prototypeWidth, 3);
            _semantic = new LayerBase<T>[] { new YoloConv<T>(prototypeWidth, 3), new YoloConv<T>(prototypeWidth, 3), Output(numClasses) };
            layers.AddRange(_protoRefine);
            layers.Add(_protoFuse);
            layers.AddRange(_semantic);
        }
        _protoCv1 = new YoloConv<T>(prototypeWidth, 3);
        _protoUpsample = new DeconvolutionalLayer<T>(prototypeWidth, 2, 2, 0, (IActivationFunction<T>)new IdentityActivation<T>());
        _protoCv2 = new YoloConv<T>(prototypeWidth, 3);
        _protoCv3 = new YoloConv<T>(numMasks, 1);
        layers.Add(_protoCv1);
        layers.Add(_protoUpsample);
        layers.Add(_protoCv2);
        layers.Add(_protoCv3);
    }

    /// <summary>Channels of the decoded output: four box values, the class scores and the mask coefficients.</summary>
    internal int OutputChannels => 4 + _numClasses + _numMasks;

    /// <summary>Classes (<c>nc</c>).</summary>
    internal int NumClasses => _numClasses;

    /// <summary>Mask coefficients per anchor (<c>nm</c>).</summary>
    internal int NumMasks => _numMasks;

    /// <summary>Distribution bins per box side (<c>reg_max</c>).</summary>
    internal int RegMax => _regMax;

    /// <summary>True for YOLO26's end-to-end head (one-to-one inference branches, <c>Proto26</c>).</summary>
    internal bool EndToEnd => _endToEnd;

    /// <summary>The strides of P3, P4 and P5.</summary>
    internal static IReadOnlyList<int> Strides => LevelStrides;

    /// <summary>Runs the head on <c>[P3, P4, P5]</c>; returns the decoded predictions and the prototypes.</summary>
    internal (Tensor<T> Predictions, Tensor<T> Prototypes) Forward(IReadOnlyList<Tensor<T>> features)
    {
        var raw = ForwardBranches(features, _endToEnd);
        var engine = AiDotNetEngine.Current;
        int batch = features[0].Shape[0];
        var distances = Integral(raw.Boxes, batch);
        var decoded = DecodeBoxes(distances, features, batch);
        var predictions = engine.TensorConcatenate(new[]
        {
            decoded,
            engine.TensorSigmoid(raw.Scores),
            raw.Coefficients,
        }, axis: 1);
        return (predictions, Prototypes(features).Prototypes);
    }

    /// <summary>
    /// The raw outputs ultralytics' <c>Segment.forward_head</c> returns for one set of branches, concatenated over the
    /// levels: box distribution logits <c>[B, 4 · reg_max, A]</c>, class logits <c>[B, nc, A]</c> and mask
    /// coefficients <c>[B, nm, A]</c>.
    /// </summary>
    /// <param name="features">The neck's P3, P4 and P5 maps.</param>
    /// <param name="oneToOne">True for YOLO26's one-to-one branches, false for the one-to-many ones.</param>
    internal YoloSegmentationRawOutputs<T> ForwardBranches(IReadOnlyList<Tensor<T>> features, bool oneToOne)
    {
        if (features is null || features.Count != LevelStrides.Length)
            throw new ArgumentException("The head reads exactly the P3, P4 and P5 maps.", nameof(features));
        if (oneToOne && !_endToEnd)
            throw new InvalidOperationException("Only the end-to-end (YOLO26) head has one-to-one branches.");
        var (boxBranch, clsBranch, maskBranch) = oneToOne ? (_box1, _cls1, _mask1) : (_box, _cls, _mask);
        var engine = AiDotNetEngine.Current;
        int batch = features[0].Shape[0];
        var boxes = new Tensor<T>[features.Count];
        var scores = new Tensor<T>[features.Count];
        var coefficients = new Tensor<T>[features.Count];
        for (int level = 0; level < features.Count; level++)
        {
            int cells = features[level].Shape[2] * features[level].Shape[3];
            boxes[level] = engine.Reshape(Run(boxBranch[level], features[level]), new[] { batch, 4 * _regMax, cells });
            scores[level] = engine.Reshape(Run(clsBranch[level], features[level]), new[] { batch, _numClasses, cells });
            coefficients[level] = engine.Reshape(Run(maskBranch[level], features[level]), new[] { batch, _numMasks, cells });
        }
        return new YoloSegmentationRawOutputs<T>(
            engine.TensorConcatenate(boxes, axis: 2),
            engine.TensorConcatenate(scores, axis: 2),
            engine.TensorConcatenate(coefficients, axis: 2));
    }

    /// <summary>
    /// The prototypes <c>[B, nm, H/4, W/4]</c> and, for YOLO26 when <paramref name="semantic"/> is set, the
    /// <c>Proto26</c> semantic logits <c>[B, nc, H/8, W/8]</c> (null otherwise).
    /// </summary>
    internal (Tensor<T> Prototypes, Tensor<T>? Semantic) ForwardPrototypes(IReadOnlyList<Tensor<T>> features, bool semantic)
        => Prototypes(features, semantic);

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

    private (Tensor<T> Prototypes, Tensor<T>? Semantic) Prototypes(IReadOnlyList<Tensor<T>> features, bool semantic = false)
    {
        var x = features[0];
        Tensor<T>? semanticLogits = null;
        if (_protoFuse is not null)
        {
            var engine = AiDotNetEngine.Current;
            for (int i = 0; i < _protoRefine.Count; i++)
                x = engine.TensorAdd(x, CvTensorOps<T>.ResizeNearest(_protoRefine[i].Forward(features[i + 1]), x.Shape[2], x.Shape[3]));
            if (semantic) semanticLogits = Run(_semantic, x);
            x = _protoFuse.Forward(x);
        }
        return (_protoCv3.Forward(_protoCv2.Forward(_protoUpsample.Forward(_protoCv1.Forward(x)))), semanticLogits);
    }

    /// <summary>
    /// Detect.bias_init: box biases 2.0 and class biases <c>log(5 / nc / (640 / stride)²)</c>, a prior of about
    /// 0.01 objects per cell. Call once the layers are materialized.
    /// </summary>
    internal void InitializeBiases()
    {
        for (int level = 0; level < LevelStrides.Length; level++)
        {
            double cells = 640.0 / LevelStrides[level];
            double classBias = Math.Log(5.0 / _numClasses / (cells * cells));
            Fill(((ConvolutionalLayer<T>)_box[level][^1]).GetBiases(), 2.0);
            Fill(((ConvolutionalLayer<T>)_cls[level][^1]).GetBiases(), classBias);
            if (!_endToEnd) continue;
            Fill(((ConvolutionalLayer<T>)_box1[level][^1]).GetBiases(), 2.0);
            Fill(((ConvolutionalLayer<T>)_cls1[level][^1]).GetBiases(), classBias);
        }
    }

    /// <summary>
    /// YOLO26 builds its one-to-one branches as <c>copy.deepcopy</c> of the one-to-many ones, so both start from the
    /// same weights. Call once the layers are materialized.
    /// </summary>
    internal void CopyOneToManyIntoOneToOne()
    {
        if (!_endToEnd) return;
        void Copy(List<LayerBase<T>[]> from, List<LayerBase<T>[]> to)
        {
            for (int level = 0; level < from.Count; level++)
                for (int i = 0; i < from[level].Length; i++)
                    to[level][i].SetParameters(from[level][i].GetParameters());
        }
        Copy(_box, _box1);
        Copy(_cls, _cls1);
        Copy(_mask, _mask1);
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
        void LoadBranches(string tag, List<LayerBase<T>[]> box, List<LayerBase<T>[]> cls, List<LayerBase<T>[]> mask)
        {
            for (int level = 0; level < LevelStrides.Length; level++)
            {
                LoadBranch(source, $"{prefix}.{tag}cv2.{level}", box[level], new[] { ".0", ".1", ".2" });
                LoadBranch(source, $"{prefix}.{tag}cv3.{level}", cls[level], cls[level].Length == 3
                    ? new[] { ".0", ".1", ".2" }
                    : new[] { ".0.0", ".0.1", ".1.0", ".1.1", ".2" });
                LoadBranch(source, $"{prefix}.{tag}cv4.{level}", mask[level], new[] { ".0", ".1", ".2" });
            }
        }
        LoadBranches("", _box, _cls, _mask);
        if (_endToEnd) LoadBranches("one2one_", _box1, _cls1, _mask1);
        string proto = prefix + ".proto";
        if (_semantic.Length > 0) LoadBranch(source, proto + ".semseg", _semantic, new[] { ".0", ".1", ".2" });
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

/// <summary>One set of the head's raw outputs, as ultralytics' <c>forward_head</c> returns them.</summary>
/// <param name="Boxes">Box distribution logits <c>[B, 4 · reg_max, A]</c> (distances in strides when reg_max is 1).</param>
/// <param name="Scores">Class logits <c>[B, nc, A]</c>.</param>
/// <param name="Coefficients">Mask coefficients <c>[B, nm, A]</c>.</param>
internal sealed record YoloSegmentationRawOutputs<T>(Tensor<T> Boxes, Tensor<T> Scores, Tensor<T> Coefficients);
