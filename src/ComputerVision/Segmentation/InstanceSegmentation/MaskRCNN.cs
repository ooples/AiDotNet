using AiDotNet.Tensors.Engines;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.Losses;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.PostProcessing;
using AiDotNet.ComputerVision.Detection.Necks;
using AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;

/// <summary>
/// Mask R-CNN for instance segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Mask R-CNN extends Faster R-CNN by adding a mask
/// prediction branch parallel to the box classification and regression branches.
/// It's a two-stage detector that first proposes regions, then classifies them
/// and predicts masks.</para>
///
/// <para>Key features:
/// - Two-stage detection with RPN and RoI heads
/// - Parallel mask prediction branch
/// - RoIAlign for precise spatial alignment
/// - Decoupled mask and class prediction
/// </para>
///
/// <para>Reference: He et al., "Mask R-CNN", ICCV 2017. The architecture, defaults and training objective are torchvision
/// 0.29's <c>maskrcnn_resnet50_fpn</c>, whose published weights load.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Mask R-CNN", "https://arxiv.org/abs/1703.06870", Year = 2017, Authors = "Kaiming He, Georgia Gkioxari, Piotr Dollár, Ross Girshick")]
public partial class MaskRCNN<T> : InstanceSegmenterBase<T>, IHostProposalVisionModel
{
    private const int FpnChannels = 256;
    private const string BackboneId = "mask-rcnn/backbone";

    [ParameterAlias(BackboneId)]
    private readonly ResNet<T> _backbone;
    private readonly FPN<T> _fpn;
    private readonly RcnnSettings _settings;
    private readonly ProposalNetwork<T> _rpn;
    private readonly RcnnBoxHead<T> _boxHead;
    private readonly RoIAlign<T> _maskRoiAlign;
    private readonly MaskHead<T> _maskHead;
    private readonly TwoStageDetectionLossOptions _lossOptions;
    private readonly NMS<T> _nms;

    // Set once published weights are loaded and saved with the model: torchvision then keeps the backbone's batch
    // statistics and trains only its last three stages.
    private bool _publishedBackbone;

    [AiDotNet.Attributes.Scratch]
    private Random? _trainingRandom;

    /// <inheritdoc/>
    public override string Name => "MaskRCNN";

    /// <summary>
    /// Creates a new Mask R-CNN model on a ResNet-50 feature pyramid.
    /// </summary>
    /// <param name="options">
    /// Segmentation options. Values left unset are torchvision's: a confidence threshold of 0.05, an NMS threshold of 0.5, at
    /// most 100 instances, and images resized to 800 pixels on the shortest side and at most 1333 on the longest.
    /// </param>
    public MaskRCNN(InstanceSegmentationOptions<T> options) : base(options)
    {
        if (options.NumClasses <= 0) throw new ArgumentOutOfRangeException(nameof(options), "Mask R-CNN needs at least one foreground class.");

        _settings = RcnnSettings.Create(options.Rcnn);
        _backbone = _settings.Backbone<T>(ResNetVariant.ResNet50, options.Rcnn);
        _fpn = new FPN<T>(_backbone.OutputChannels.ToArray(), FpnChannels, weightGain: 3.0);
        _rpn = new ProposalNetwork<T>(FpnChannels, _settings);
        _boxHead = new RcnnBoxHead<T>(FpnChannels, options.NumClasses, _settings);
        _maskHead = new MaskHead<T>(FpnChannels, options.NumClasses + BackgroundMasks, options.MaskResolution);
        _maskRoiAlign = new RoIAlign<T>(_maskHead.RoiSize, _settings.SamplingRatio, _settings.AlignedPooling);
        var initial = TorchvisionRcnnCheckpoint.InitialWeights(AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom(), _settings.Preset);
        if (_settings.Preset == RcnnPreset.MMDetection) _fpn.LoadTorchWeights(initial.WithPrefix("backbone.fpn."));
        _rpn.LoadTorchWeights(initial);
        _boxHead.LoadTorchWeights(initial);
        _maskHead.LoadTorchWeights(initial);
        _nms = new NMS<T>();
        _lossOptions = (options.TwoStageLoss ?? new TwoStageDetectionLossOptions()).TorchvisionSnapshot();
        // Layers start in training mode, in which a batch norm would read the image's own statistics.
        SetTrainingModeCore(false);
    }

    /// <inheritdoc/>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        // A concrete ResNet would otherwise be saved as child state only. The optimizer
        // needs its live tensors so FrozenTensors can exclude just the frozen stages and norms.
        RegisterParameterComponent(BackboneId, _backbone);
    }

    // The mask channels before the first class.
    private int BackgroundMasks => _settings.PredictsBackgroundShapes ? 1 : 0;

    /// <inheritdoc/>
    private protected override bool SupportsRcnnOptions => true;

    /// <summary>
    /// torchvision's recipe (references/detection/train.py): SGD with momentum 0.9 and weight decay 0.0001 at the learning
    /// rate 0.02 it states for 16 images scaled to one image.
    /// </summary>
    private protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateTrainingOptimizer()
        => new ReferenceSgdOptimizer<T>(this, 0.02 / 16, 0.9, 0.0001);

    /// <inheritdoc/>
    /// <remarks>
    /// From published weights torchvision trains the last three backbone stages only and holds every backbone batch norm
    /// fixed (<c>trainable_backbone_layers=3</c>, <c>FrozenBatchNorm2d</c>); from random weights it trains everything.
    /// <see cref="RcnnOptions.TrainBackboneNormWeights"/> decides about the norms' scale and shift.
    /// </remarks>
    internal override IEnumerable<Tensor<T>> FrozenTensors()
        => _publishedBackbone
            ? TorchvisionRcnnCheckpoint.FrozenTensors(_backbone.Trunk, TorchvisionRcnnCheckpoint.PublishedTrainableLayers,
                normsFixed: !_settings.TrainBackboneNormWeights)
            : base.FrozenTensors();

    /// <summary>The RoI head classifies one image's proposals, so Predict runs the forward per image (#2988).</summary>
    internal override bool ForwardHandlesOneImage => true;

    /// <inheritdoc/>
    /// <remarks>
    /// Heads, in order: class logits [proposals, K + 1], class-specific box deltas
    /// [proposals, (K + 1) x 4], proposal boxes [proposals, 4], the proposal network's logit and its four deltas per anchor.
    /// The per-RoI heads are padded with zero rows to the number of proposals kept at inference (as in FasterRCNN)
    /// so the raw prediction layout depends only on the input shape, even when batch statistics change
    /// how many proposals NMS keeps.
    /// </remarks>
    protected override List<Tensor<T>> Forward(Tensor<T> input)
    {
        var (pyramid, regions) = Propose(input);
        var (boxes, owners) = RcnnBoxHead<T>.Join(_rpn.Proposals(regions, WholeInput(input), _settings.InferenceProposals, _settings.InferenceProposals));
        var (logits, deltas) = _boxHead.Forward(pyramid, _backbone.Strides, boxes, owners);
        var outputs = new List<Tensor<T>> { logits, deltas, new Tensor<double>(boxes, new[] { owners.Length, 4 }).Cast<T>() };
        for (int head = 0; head < outputs.Count; head++)
            outputs[head] = CvTensorOps<T>.PadRows(outputs[head], _settings.InferenceProposals);
        outputs.Add(regions.Objectness);
        outputs.Add(regions.Deltas);
        return outputs;
    }

    private static RcnnBoxes.Frame WholeInput(Tensor<T> input) => new(0, 0, input.Shape[3], input.Shape[2]);

    private protected override void SetTrainingModeCore(bool training)
    {
        base.SetTrainingModeCore(training);
        _backbone.SetTrainingMode(training && !_publishedBackbone);
        _fpn.SetTrainingMode(training);
    }

    /// <summary>Output 2, the proposal boxes the RoI heads classified, is data: training cannot change it.</summary>
    protected override IReadOnlyCollection<int> DataOutputIndices => ProposalBoxesOutput;

    private static readonly int[] ProposalBoxesOutput = { 2 };

    /// <inheritdoc/>
    protected override void MaterializeAuxiliaryHeads()
        => _maskHead.Forward(new Tensor<T>(new[] { 1, FpnChannels, _maskHead.RoiSize, _maskHead.RoiSize }));

    /// <inheritdoc/>
    /// <remarks>
    /// The image holds pixel values from 0 to 255 at any size. It is resized as <see cref="InstanceSegmentationOptions{T}.InputSize"/>
    /// says (shortest and longest side) and normalized with ImageNet's mean and standard deviation; boxes and masks are
    /// returned at the image's own size. Only the first image of a batch is segmented.
    /// </remarks>
    public override InstanceSegmentationResult<T> Segment(Tensor<T> image)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (image.Rank != 4 || image.Shape[0] < 1 || image.Shape[1] != 3)
            throw new ArgumentException("Mask R-CNN segments a three-channel image [1, 3, H, W].", nameof(image));

        var startTime = DateTime.UtcNow;
        int imageHeight = image.Shape[2];
        int imageWidth = image.Shape[3];
        if (image.Shape[0] > 1) image = Engine.TensorSlice(image, new[] { 0, 0, 0, 0 }, new[] { 1, 3, imageHeight, imageWidth });

        var published = RcnnSettings.Defaults(_settings.Preset);
        var (input, transform) = Prepare(image);
        var frame = new RcnnBoxes.Frame(0, 0, transform.ResizedWidth, transform.ResizedHeight);

        var (pyramid, regions) = Propose(input);
        var (proposals, owners) = RcnnBoxHead<T>.Join(_rpn.Proposals(regions, frame, _settings.InferenceProposals, _settings.InferenceProposals));
        var (logits, deltas) = _boxHead.Forward(pyramid, _backbone.Strides, proposals, owners);
        double confidence = Options.HasConfidenceThreshold ? NumOps.ToDouble(Options.ConfidenceThreshold) : published.Confidence;
        var candidates = _boxHead.Candidates(logits.Contiguous().Cast<double>().ToArray(), deltas.Contiguous().Cast<double>().ToArray(),
            proposals, _lossOptions.BoxRegressionWeights(0), frame, confidence);
        var detections = _nms.ApplyClassAware(candidates.Select(c => DetectionImageTransform.CreateDetection<T>(
            c.X1, c.Y1, c.X2, c.Y2, c.Class, c.Score)).ToList(), NumOps.ToDouble(Options.NmsThreshold)).Take(Options.MaxDetections).ToList();

        return new InstanceSegmentationResult<T>
        {
            Instances = Masks(pyramid, detections, transform, imageHeight, imageWidth),
            InferenceTime = DateTime.UtcNow - startTime,
            ImageWidth = imageWidth,
            ImageHeight = imageHeight
        };
    }

    /// <summary>
    /// The paper's mask inference: the mask branch runs on the detected boxes, and each detection takes the mask of its
    /// class, pasted at the image's size.
    /// </summary>
    private List<InstanceMask<T>> Masks(List<Tensor<T>> pyramid, List<Detection<T>> detections, DetectionImageTransform transform,
        int imageHeight, int imageWidth)
    {
        var instances = new List<InstanceMask<T>>(detections.Count);
        if (detections.Count == 0) return instances;
        var corners = detections.Select(d => d.Box.ToXYXY()).ToArray();
        var boxes = corners.SelectMany(c => new[] { c.Item1, c.Item2, c.Item3, c.Item4 }).ToArray();
        int side = _maskHead.MaskResolution;
        var chosen = ClassMasks(pyramid, boxes, new int[detections.Count], detections.Select(d => d.ClassId + BackgroundMasks).ToArray());
        var probabilities = Engine.Sigmoid(chosen).Contiguous().Cast<double>().ToArray();

        int position = 0;
        double threshold = NumOps.ToDouble(Options.MaskThreshold);
        foreach (var detection in detections)
        {
            int index = position++;
            var (left, top, right, bottom) = corners[index];
            var (x1, y1, x2, y2) = transform.ToImage(left, top, right, bottom);
            // Detectron2's detector_postprocess drops the boxes left empty.
            if (_settings.Preset == RcnnPreset.Detectron2 && !(x2 > x1 && y2 > y1)) continue;
            var mask = _settings.BinaryMasks
                ? SampleMask(probabilities, index * side * side, side, x1, y1, x2, y2, imageHeight, imageWidth)
                : PasteMask(probabilities, index * side * side, side, x1, y1, x2, y2, imageHeight, imageWidth);
            instances.Add(new InstanceMask<T>(
                DetectionImageTransform.CreateBox<T>(x1, y1, x2, y2),
                new Tensor<double>(Cut(mask, threshold, _settings.BinaryMasks), new[] { imageHeight, imageWidth }).Cast<T>(),
                detection.ClassId, detection.Confidence));
        }
        return instances;
    }

    /// <summary>1 for the values above the threshold, or from it on, and 0 for the others.</summary>
    private static double[] Cut(double[] values, double threshold, bool inclusive)
        => Array.ConvertAll(values, value => value > threshold || (inclusive && value == threshold) ? 1.0 : 0.0);

    /// <summary>The mask logits <c>[boxes, side * side]</c> of one mask channel per box.</summary>
    private Tensor<T> ClassMasks(List<Tensor<T>> pyramid, double[] boxes, int[] images, int[] channels)
    {
        int count = images.Length, side = _maskHead.MaskResolution, maps = Options.NumClasses + BackgroundMasks;
        var rois = new Tensor<double>(boxes, new[] { count, 4 }).Cast<T>();
        var logits = _maskHead.Forward(FpnRoIPooler<T>.Pool(_maskRoiAlign, pyramid, _backbone.Strides, rois, images, _settings.Preset));
        return CvTensorOps<T>.Select(Engine.Reshape(logits, new[] { count * maps, side * side }),
            channels.Select((channel, i) => (i * maps) + channel).ToArray(), 0);
    }

    /// <summary>
    /// <c>paste_masks_in_image</c>: the mask with a border of one zero pixel, resized bilinearly to its box enlarged by the
    /// same border and truncated to whole pixels, on an empty image.
    /// </summary>
    internal static double[] PasteMask(double[] masks, int start, int side, double x1, double y1, double x2, double y2,
        int imageHeight, int imageWidth)
    {
        int padded = side + 2;
        var bordered = new double[padded * padded];
        for (int row = 0; row < side; row++)
            Array.Copy(masks, start + (row * side), bordered, ((row + 1) * padded) + 1, side);

        double scale = (double)padded / side;
        double halfWidth = (x2 - x1) * 0.5 * scale, halfHeight = (y2 - y1) * 0.5 * scale;
        double centerX = (x2 + x1) * 0.5, centerY = (y2 + y1) * 0.5;
        int left = (int)(centerX - halfWidth), top = (int)(centerY - halfHeight);
        int right = (int)(centerX + halfWidth), bottom = (int)(centerY + halfHeight);
        int width = Math.Max(right - left + 1, 1), height = Math.Max(bottom - top + 1, 1);
        var resized = CvTensorOps<double>.ResizeBilinearHalfPixel(
            new Tensor<double>(bordered, new[] { 1, 1, padded, padded }), height, width).Contiguous().ToArray();

        var image = new double[imageHeight * imageWidth];
        int firstX = Math.Max(left, 0), endX = Math.Min(right + 1, imageWidth);
        for (int y = Math.Max(top, 0); y < Math.Min(bottom + 1, imageHeight) && endX > firstX; y++)
            Array.Copy(resized, ((y - top) * width) + firstX - left, image, (y * imageWidth) + firstX, endX - firstX);
        return image;
    }

    /// <summary>
    /// <c>_do_paste_mask</c> of Detectron2 and MMDetection: every pixel centre of the image reads the mask bilinearly at its
    /// place in the box, with zeros around the mask (<c>grid_sample</c>, <c>align_corners=False</c>).
    /// </summary>
    internal static double[] SampleMask(double[] masks, int start, int side, double x1, double y1, double x2, double y2,
        int imageHeight, int imageWidth)
    {
        var image = new double[imageHeight * imageWidth];
        if (!(x2 > x1) || !(y2 > y1)) return image;
        double Cell(int row, int column) => row >= 0 && row < side && column >= 0 && column < side ? masks[start + (row * side) + column] : 0.0;
        // Beyond half a mask cell around the box everything is zero.
        double marginX = (x2 - x1) / side, marginY = (y2 - y1) / side;
        int firstX = Math.Max((int)Math.Floor(x1 - marginX), 0), endX = Math.Min((int)Math.Ceiling(x2 + marginX), imageWidth);
        int firstY = Math.Max((int)Math.Floor(y1 - marginY), 0), endY = Math.Min((int)Math.Ceiling(y2 + marginY), imageHeight);
        for (int y = firstY; y < endY; y++)
        {
            double sourceY = ((y + 0.5 - y1) / (y2 - y1) * side) - 0.5;
            int row = (int)Math.Floor(sourceY);
            double lower = sourceY - row;
            for (int x = firstX; x < endX; x++)
            {
                double sourceX = ((x + 0.5 - x1) / (x2 - x1) * side) - 0.5;
                int column = (int)Math.Floor(sourceX);
                double right = sourceX - column;
                image[(y * imageWidth) + x] = ((1 - lower) * (((1 - right) * Cell(row, column)) + (right * Cell(row, column + 1))))
                    + (lower * (((1 - right) * Cell(row + 1, column)) + (right * Cell(row + 1, column + 1))));
            }
        }
        return image;
    }

    /// <summary>The network input of a picture <c>[N, 3, H, W]</c> with values from 0 to 255, and the transform that made it.</summary>
    private (Tensor<T> Input, DetectionImageTransform Transform) Prepare(Tensor<T> image)
    {
        // HasInputSize also inspects both entries to detect in-place edits to the default array.
        var size = Options.InputSize;
        if (size is null || size.Length != 2 || size[0] <= 0 || size[1] <= 0)
            throw new ArgumentException("InputSize must contain exactly two positive dimensions [height, width].", nameof(Options.InputSize));

        var published = RcnnSettings.Defaults(_settings.Preset);
        var (height, width) = Options.HasInputSize ? (size[0], size[1]) : (published.InputHeight, published.InputWidth);
        var transform = DetectionImageTransform.Create(published.Resize, image.Shape[2], image.Shape[3], height, width, published.Interpolation);
        return (transform.Pad(Normalize(transform.Resize(image), published), 0.0), transform);
    }

    private Tensor<T> Normalize(Tensor<T> image, DetectorDefaults published)
    {
        var scaled = Engine.TensorMultiplyScalar(image, NumOps.FromDouble(1.0 / 255.0));
        return CvTensorOps<T>.NormalizeChannels(scaled, published.Mean ?? new[] { 0.0, 0.0, 0.0 }, published.Std ?? new[] { 1.0, 1.0, 1.0 });
    }

    /// <summary>
    /// Trains every branch with the Mask R-CNN multi-task loss L = L_cls + L_box + L_mask, plus the
    /// RPN's proposal loss (He et al. 2017, section 3).
    /// </summary>
    /// <param name="input">One model-ready image [1, 3, H, W], as for Predict.</param>
    /// <param name="targets">The image's objects; each mask is [H, W] over the input.</param>
    /// <remarks>
    /// <para>
    /// The proposal and box losses are Faster R-CNN's (see <see cref="FasterRCNN{T}.TrainDetections"/>). The mask loss is
    /// defined only on the sampled foreground RoIs: for a RoI matched to an object of class k, the average per-pixel binary
    /// cross-entropy of the k-th sigmoid mask against the object's mask resampled to the RoI by RoIAlign at 28x28. Other
    /// classes' masks do not contribute, which decouples mask and class prediction.
    /// </para>
    /// </remarks>
    public void TrainInstances(Tensor<T> input, IReadOnlyList<InstanceSegmentationTrainingTarget<T>> targets)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (input.Rank != 4 || input.Shape[0] != 1)
            throw new ArgumentException("Mask R-CNN trains on one three-channel NCHW image [1, 3, H, W] per step.", nameof(input));
        TrainInstanceBatch(input, new[] { targets });
    }

    /// <summary>One training step on a batch <c>[N, 3, H, W]</c> with each image's objects.</summary>
    internal void TrainInstanceBatch(Tensor<T> input, IReadOnlyList<IReadOnlyList<InstanceSegmentationTrainingTarget<T>>> targets)
    {
        if (input.Rank != 4 || input.Shape[0] != targets.Count || input.Shape[1] != 3 || input.Shape[2] <= 0 || input.Shape[3] <= 0)
            throw new ArgumentException("Mask R-CNN trains on three-channel NCHW images [N, 3, H, W].", nameof(input));
        int height = input.Shape[2];
        int width = input.Shape[3];
        foreach (var target in targets.SelectMany(objects => objects))
        {
            if (target is null) throw new ArgumentException("Targets cannot contain null entries.", nameof(targets));
            if (target.ClassId >= Options.NumClasses)
                throw new ArgumentException($"Class {target.ClassId} is outside the model's {Options.NumClasses} classes.", nameof(targets));
            if (target.Mask.Shape[0] != height || target.Mask.Shape[1] != width)
                throw new ArgumentException($"Each mask must be [{height}, {width}], the input's size.", nameof(targets));
        }

        var random = EvaluationRandom
            ?? (_trainingRandom ??= AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.CreateComponentRandom(Options.RandomSeed));
        TrainWithTargets(input, targets, image => new List<Tensor<T>> { image },
            (images, objects) => InstanceLoss(images[0], objects, random));
    }

    /// <summary>The training objective of a batch, for the network's current weights and mode.</summary>
    internal Tensor<T> InstanceLoss(Tensor<T> input, IReadOnlyList<IReadOnlyList<InstanceSegmentationTrainingTarget<T>>> targets, Random random)
    {
        int height = input.Shape[2], width = input.Shape[3];
        var gold = targets.Select(objects => (IReadOnlyList<double[]>)objects
            .Select(target => TwoStageTargets.PixelCorners(target.Box, width, height)).ToList()).ToList();

        var (pyramid, regions) = Propose(input);
        var loss = _rpn.Loss(regions, gold, WholeInput(input), _lossOptions, random);
        var samples = _rpn.Proposals(regions, WholeInput(input), _settings.TrainingCandidates, _settings.TrainingProposals)
            .Select((proposals, b) => RcnnBoxHead<T>.Sample(proposals, gold[b], targets[b].Select(target => target.ClassId).ToList(), _lossOptions, random,
                matchLowQuality: _settings.AssignsBestToItsObject ? true : null)).ToList();
        var (boxes, owners) = RcnnBoxHead<T>.Join(samples.Select(sample => sample.Boxes).ToList());
        var (logits, deltas) = _boxHead.Forward(pyramid, _backbone.Strides, boxes, owners);
        loss = Engine.TensorAdd(loss, _boxHead.Loss(logits, deltas, samples, gold, _lossOptions));

        var foreground = samples.SelectMany((sample, b) => Enumerable.Range(0, sample.Classes.Length)
            .Where(i => sample.Classes[i] > 0).Select(i => (Image: b, Row: i))).ToList();
        if (foreground.Count == 0) return loss;
        var maskBoxes = foreground.SelectMany(f => samples[f.Image].Boxes.Skip(4 * f.Row).Take(4)).ToArray();
        var picked = ClassMasks(pyramid, maskBoxes, foreground.Select(f => f.Image).ToArray(),
            foreground.Select(f => samples[f.Image].Classes[f.Row] - 1 + BackgroundMasks).ToArray());

        // project_masks_on_boxes and crop_and_resize: RoIAlign over the objects' masks at the input's scale, with as many samples
        // as it has pixels; MMDetection and Detectron2 shift the samples by half a pixel and cut the result at a half.
        int side = _maskHead.MaskResolution;
        var firstObject = new int[targets.Count];
        for (int b = 1; b < firstObject.Length; b++) firstObject[b] = firstObject[b - 1] + targets[b - 1].Count;
        var masks = Engine.TensorConcatenate(targets.SelectMany(objects => objects)
            .Select(target => Engine.Reshape(target.Mask, new[] { 1, 1, height, width })).ToArray(), 0);
        var goal = Engine.Reshape(CvTensorOps<T>.RoIAlign(masks, maskBoxes,
            foreground.Select(f => firstObject[f.Image] + samples[f.Image].Objects[f.Row]).ToArray(), 1.0, side, samplingRatio: 0,
                aligned: _settings.BinaryMasks),
            new[] { foreground.Count, side * side });
        if (_settings.BinaryMasks)
            goal = new Tensor<double>(Cut(goal.Contiguous().Cast<double>().ToArray(), 0.5, inclusive: true), goal.Shape.ToArray()).Cast<T>();

        // Binary cross-entropy with logits: softplus(x) - x y.
        var crossEntropy = Engine.TensorSubtract(Engine.Softplus(picked), Engine.TensorMultiply(picked, goal));
        return Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(Engine.ReduceSum(crossEntropy, null),
            NumOps.FromDouble(1.0 / ((double)foreground.Count * side * side))));
    }

    private (List<Tensor<T>> Pyramid, ProposalNetwork<T>.Output Regions) Propose(Tensor<T> input)
    {
        var pyramid = _fpn.Forward(_backbone.ExtractFeatures(_settings.Channels(input)));
        return (pyramid, _rpn.Forward(pyramid, input.Shape[2], input.Shape[3]));
    }

    /// <summary>
    /// The pyramid levels P2 to P5, the image's best <paramref name="maxProposals"/> proposals as (x1, y1, x2, y2) in input
    /// pixels, best first, and every anchor in level order P2 to P6 with the number of anchors on each level.
    /// </summary>
    internal (List<Tensor<T>> Pyramid, double[] Proposals, double[] Anchors, int[] LevelCounts) ProposeRegions(Tensor<T> image, int maxProposals)
    {
        var (pyramid, regions) = Propose(image);
        var proposals = _rpn.Proposals(regions, WholeInput(image), _settings.InferenceProposals, _settings.InferenceProposals)[0];
        return (pyramid, proposals.Take(4 * maxProposals).ToArray(), regions.Anchors, regions.LevelCounts);
    }

    /// <inheritdoc/>
    public override long GetParameterCount() => ParameterCount;

    /// <inheritdoc/>
    /// <remarks>
    /// Reads this library's own files and the ResNet-50-FPN checkpoints of the project <see cref="RcnnOptions.Preset"/> names:
    /// torchvision's and MMDetection's (.pth or .safetensors) and Detectron2's (.pkl or .pth). torchvision's COCO weights need
    /// <see cref="InstanceSegmentationOptions{T}.NumClasses"/> = 90, because it numbers the classes by COCO category id; the
    /// others 80.
    /// </remarks>
    public override async Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default)
    {
        string path = await DetectorCheckpoint.ResolveFileAsync(new WeightDownloader(), pathOrUrl, cancellationToken).ConfigureAwait(false);
        if (DetectorCheckpoint.IsTorch(path))
        {
            RcnnCheckpointNames.Load(path, Name, _settings.Preset, LoadTorchWeights);
            return;
        }

        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream);
        int magic = reader.ReadInt32();
        if (magic != WeightFileMagic)
            throw new InvalidDataException($"Invalid MaskRCNN model file. Expected magic 0x{WeightFileMagic:X8}, got 0x{magic:X8}");
        // Version 3 has one objectness logit per anchor and a background mask; earlier heads cannot be converted.
        int version = reader.ReadInt32();
        if (version != WeightFileVersion)
            throw new InvalidDataException($"Unsupported MaskRCNN model version: {version} (expected {WeightFileVersion}).");
        string name = reader.ReadString();
        if (name != Name)
            throw new InvalidOperationException($"MaskRCNN configuration mismatch. Expected name={Name}, got name={name}");

        _settings.RequirePreset(reader.ReadInt32());
        bool published = reader.ReadBoolean();
        _backbone.ReadParameters(reader);
        _fpn.ReadParameters(reader);
        _rpn.ReadParameters(reader);
        _boxHead.ReadParameters(reader);
        _maskHead.ReadParameters(reader);
        _publishedBackbone = published;
    }

    /// <summary>Loads a <c>MaskRCNN</c> state dict of the preset's project with a ResNet-50-FPN backbone.</summary>
    /// <param name="source">The state dict.</param>
    /// <param name="batchNormEpsilon">The epsilon the checkpoint's batch norms run with.</param>
    internal void LoadTorchWeights(ModelLoading.TorchTensorSource source, double batchNormEpsilon = TorchvisionRcnnCheckpoint.LayerEpsilon)
    {
        source = RcnnCheckpointNames.AsTorchvision(source, _settings.Preset);
        TorchvisionRcnnCheckpoint.RequireClasses(source, Options.NumClasses);
        TorchvisionRcnnCheckpoint.LoadBackbone(source, _backbone, _fpn, batchNormEpsilon);
        _rpn.LoadTorchWeights(source);
        _boxHead.LoadTorchWeights(source);
        _maskHead.LoadTorchWeights(source);
        _publishedBackbone = true;
    }

    private const int WeightFileMagic = 0x4D524E4E; // "MRNN" (Mask RCNN) in ASCII
    private const int WeightFileVersion = 3;

    /// <inheritdoc/>
    public override void SaveWeights(string path)
    {
        ResolveDeferredParameters();
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);
        writer.Write(WeightFileMagic);
        writer.Write(WeightFileVersion);
        writer.Write(Name);
        writer.Write((int)_settings.Preset);
        writer.Write(_publishedBackbone);
        _backbone.WriteParameters(writer);
        _fpn.WriteParameters(writer);
        _rpn.WriteParameters(writer);
        _boxHead.WriteParameters(writer);
        _maskHead.WriteParameters(writer);
    }
}
