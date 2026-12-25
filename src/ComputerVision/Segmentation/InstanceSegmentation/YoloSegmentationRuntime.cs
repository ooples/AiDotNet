using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.PostProcessing;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;

/// <summary>
/// What the YOLO instance segmenters (<see cref="YOLOv8Seg{T}"/>, <see cref="YOLOv9Seg{T}"/>,
/// <see cref="YOLO11Seg{T}"/>, <see cref="YOLOv12Seg{T}"/>, <see cref="YOLO26Seg{T}"/>) share: the network, the
/// padding to the stride, and ultralytics' prediction post-processing (confidence filter, class-aware NMS or the
/// end-to-end top-k, and YOLACT mask assembly).
/// </summary>
internal sealed class YoloSegmentationRuntime<T> : ILayerAliasOwner<T>
{
    /// <inheritdoc />
    /// <remarks>A restore or clone that replaces the model's layers repoints this graph at them, so prediction runs the
    /// restored weights; a saved model of another configuration (another layer count) is rejected.</remarks>
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "YOLO segmenter");

    // Ultralytics LetterBox pads with grey 114 on a 0-255 scale; the models take images scaled to [0, 1].
    private const double PadValue = 114.0 / 255.0;
    private const int MaxNmsCandidates = 30000;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    internal YoloSegmentationRuntime(YoloSegmentationFamily family, ModelSize size, int numClasses, int inputChannels,
        List<LayerBase<T>> layers)
    {
        Network = new YoloSegmentationNetwork<T>(family, size, numClasses, layers);
        Network.Materialize(inputChannels);
        NumClasses = numClasses;
        Loss = new YoloSegmentationLoss<T>(numClasses, Network.Head.RegMax, Network.Head.EndToEnd);
    }

    /// <summary>The ultralytics training loss of this model's generation.</summary>
    internal YoloSegmentationLoss<T> Loss { get; }

    /// <summary>
    /// Checks a training batch and converts its objects to the loss's layout. The images must be <c>[B, C, H, W]</c>
    /// with sides that are multiples of 32 (ultralytics trains at such sizes; no letterbox is applied here).
    /// </summary>
    /// <exception cref="NotSupportedException">The batch is valid, but the training loss is not available in this version.</exception>
    internal YoloSegmentationTargets PrepareTargets(Tensor<T> input,
        IReadOnlyList<IReadOnlyList<InstanceSegmentationTrainingTarget<T>>> targets)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (input.Rank != 4 || input.Shape[0] <= 0)
            throw new ArgumentException("Training takes an image batch [B, C, H, W].", nameof(input));
        if (input.Shape[2] % 32 != 0 || input.Shape[3] % 32 != 0)
            throw new ArgumentException($"Training images need sides that are multiples of 32; got {input.Shape[2]}x{input.Shape[3]}.", nameof(input));
        if (targets.Count != input.Shape[0])
            throw new ArgumentException($"The batch has {input.Shape[0]} images but {targets.Count} target lists.", nameof(targets));
        var prepared = YoloSegmentationTargets.FromInstances(targets, input.Shape[2], input.Shape[3], NumClasses);
        YoloSegmentationLoss<T>.RequireAvailable();
        return prepared;
    }

    /// <summary>
    /// The training objective: the network's training forward scored by <see cref="Loss"/>, with YOLO26's
    /// one-to-many weight <paramref name="oneToManyWeight"/>.
    /// </summary>
    internal Tensor<T> TrainingObjective(Tensor<T> input, YoloSegmentationTargets targets,
        double oneToManyWeight = YoloSegmentationLoss<T>.InitialOneToManyWeight)
        => Loss.Objective(Network.ForwardTraining(input), targets, oneToManyWeight);

    internal YoloSegmentationNetwork<T> Network { get; }

    internal int NumClasses { get; }

    /// <summary>
    /// Runs the network on a <c>[B, C, H, W]</c> batch, padding the bottom and right edges to multiples of 32 as
    /// ultralytics' letterbox does, so boxes stay in the input's pixel coordinates.
    /// </summary>
    internal (Tensor<T> Predictions, Tensor<T> Prototypes) Run(Tensor<T> input)
    {
        int padH = (32 - input.Shape[2] % 32) % 32, padW = (32 - input.Shape[3] % 32) % 32;
        if (padH > 0 || padW > 0)
            input = AiDotNetEngine.Current.TensorConstantPad(input, new[] { 0, padW, 0, padH }, NumOps.FromDouble(PadValue));
        return Network.Forward(input);
    }

    /// <summary>Loads an ultralytics segmentation state dict into the network.</summary>
    internal void LoadTorchWeights(TorchTensorSource source) => Network.LoadTorchWeights(source);

    /// <summary>
    /// Ultralytics' segmentation prediction for one image: the boxes that pass <paramref name="confidence"/>, reduced
    /// by class-aware NMS at <paramref name="iou"/> (or, for the end-to-end YOLO26 head, by its top-k), each with the
    /// mask <c>sigmoid(coefficients · prototypes) &gt; 0.5</c> upsampled bilinearly to the image and cropped to the box.
    /// A detection whose mask is empty is dropped, as <c>SegmentationPredictor.construct_result</c> drops it.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("One score conversion per kept detection candidate (at most the NMS candidate cap), not per tensor element; the head's tensors are read as whole arrays.")]
    internal InstanceSegmentationResult<T> DetectInstances(Tensor<T> image, int maxInstances, double confidence, double iou)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        if (image.Rank == 3) image = image.Reshape(new[] { 1, image.Shape[0], image.Shape[1], image.Shape[2] });
        if (image.Rank != 4 || image.Shape[0] != 1)
            throw new ArgumentException("DetectInstances takes one image, [C, H, W] or [1, C, H, W].", nameof(image));
        int height = image.Shape[2], width = image.Shape[3];
        var (predictions, prototypes) = Run(image);
        // The network ran on the image padded at the bottom and right to multiples of 32; a box wholly in that
        // padding shows nothing of the image and is dropped before it can take a result slot.
        bool Visible(double[] values, int anchors, int a)
        {
            var (left, top, right, bottom) = Corners(values, anchors, a);
            return right > 0 && bottom > 0 && left < width && top < height && right > left && bottom > top;
        }

        int channels = predictions.Shape[1], anchors = predictions.Shape[2], masks = channels - 4 - NumClasses;
        var p = ToDoubles(predictions);
        var candidates = new List<(int Anchor, int Class, double Score)>();
        if (Network.CornerBoxes)
        {
            // Detect.get_topk_index: the max_det anchors with the highest class score, then the max_det best
            // (anchor, class) pairs among them; the confidence threshold applies afterwards.
            var best = Enumerable.Range(0, anchors)
                .Where(a => Visible(p, anchors, a))
                .Select(a => (Anchor: a, Score: Enumerable.Range(0, NumClasses).Max(c => p[(4 + c) * anchors + a])))
                .OrderByDescending(t => t.Score).Take(maxInstances).ToList();
            candidates = best
                .SelectMany(t => Enumerable.Range(0, NumClasses).Select(c => (t.Anchor, Class: c, Score: p[(4 + c) * anchors + t.Anchor])))
                .OrderByDescending(t => t.Score).Take(maxInstances)
                .Where(t => t.Score > confidence).ToList();
        }
        else
        {
            for (int a = 0; a < anchors; a++)
            {
                int bestClass = 0;
                for (int c = 1; c < NumClasses; c++)
                    if (p[(4 + c) * anchors + a] > p[(4 + bestClass) * anchors + a]) bestClass = c;
                double score = p[(4 + bestClass) * anchors + a];
                if (score > confidence && Visible(p, anchors, a)) candidates.Add((a, bestClass, score));
            }
            candidates = candidates.OrderByDescending(t => t.Score).Take(MaxNmsCandidates).ToList();
        }

        var detections = candidates.Select(t => (t.Anchor, Detection: new Detection<T>(Box(p, anchors, t.Anchor), t.Class, NumOps.FromDouble(t.Score)))).ToList();
        List<(int Anchor, Detection<T> Detection)> kept;
        if (Network.CornerBoxes)
        {
            kept = detections;
        }
        else
        {
            var survivors = new HashSet<Detection<T>>(new NMS<T>().ApplyClassAware(detections.Select(d => d.Detection).ToList(), iou));
            kept = detections.Where(d => survivors.Contains(d.Detection)).Take(maxInstances).ToList();
        }

        var protos = ToDoubles(prototypes);
        int ph = prototypes.Shape[2], pw = prototypes.Shape[3];
        // The prototypes cover the padded image; the masks are read at the original pixels.
        int paddedHeight = height + (32 - height % 32) % 32, paddedWidth = width + (32 - width % 32) % 32;
        var instances = new List<InstanceMask<T>>(kept.Count);
        foreach (var (anchor, detection) in kept)
        {
            var coefficients = new double[masks];
            for (int k = 0; k < masks; k++) coefficients[k] = p[(4 + NumClasses + k) * anchors + anchor];
            // ops.scale_boxes clips every box to the image.
            var box = Clip(detection.Box, height, width);
            box.ClassIndex = detection.ClassId;
            var mask = AssembleMask(coefficients, protos, ph, pw, height, width, paddedHeight, paddedWidth, box, out bool any);
            if (!any) continue;
            instances.Add(new InstanceMask<T>(box, mask, detection.ClassId, detection.Confidence));
        }
        sw.Stop();
        return new InstanceSegmentationResult<T>
        {
            Instances = instances,
            ImageHeight = height,
            ImageWidth = width,
            InferenceTime = sw.Elapsed,
        };
    }

    // The head's outputs at full precision, so thresholds, NMS and mask signs see the values the network computed.
    private static double[] ToDoubles(Tensor<T> tensor) => tensor.Contiguous().Cast<double>().ToArray();

    private BoundingBox<T> Box(double[] p, int anchors, int a)
    {
        var (x1, y1, x2, y2) = Corners(p, anchors, a);
        return new BoundingBox<T>(NumOps.FromDouble(x1), NumOps.FromDouble(y1), NumOps.FromDouble(x2), NumOps.FromDouble(y2),
            BoundingBoxFormat.XYXY);
    }

    // The anchor's box as (x1, y1, x2, y2): the end-to-end head emits corners, the others centre and size.
    private (double X1, double Y1, double X2, double Y2) Corners(double[] p, int anchors, int a)
    {
        double b0 = p[a], b1 = p[anchors + a], b2 = p[2 * anchors + a], b3 = p[3 * anchors + a];
        return Network.CornerBoxes ? (b0, b1, b2, b3) : (b0 - b2 / 2, b1 - b3 / 2, b0 + b2 / 2, b1 + b3 / 2);
    }

    private static BoundingBox<T> Clip(BoundingBox<T> box, int height, int width)
    {
        double Bound(T v, int limit) => Math.Min(Math.Max(NumOps.ToDouble(v), 0.0), limit);
        return new BoundingBox<T>(NumOps.FromDouble(Bound(box.X1, width)), NumOps.FromDouble(Bound(box.Y1, height)),
            NumOps.FromDouble(Bound(box.X2, width)), NumOps.FromDouble(Bound(box.Y2, height)), BoundingBoxFormat.XYXY);
    }

    /// <summary>
    /// Per-pixel class scores <c>[classes, H, W]</c> of a detection result, the dense form <c>Segment</c> promises: each
    /// class's score at a pixel is the highest confidence among that class's instances whose mask covers it, 0 where none
    /// does.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("One confidence conversion per detected instance, not per pixel; the masks are read as whole arrays.")]
    internal static Tensor<T> ClassScores(InstanceSegmentationResult<T> result, int classes)
    {
        if (result is null) throw new ArgumentNullException(nameof(result));
        int height = result.ImageHeight, width = result.ImageWidth, plane = height * width;
        var scores = new double[classes * plane];
        foreach (var instance in result.Instances)
        {
            if (instance.ClassId < 0 || instance.ClassId >= classes) continue;
            double confidence = NumOps.ToDouble(instance.Confidence);
            var mask = instance.Mask.Contiguous().Cast<double>().ToArray();
            int offset = instance.ClassId * plane;
            for (int i = 0; i < plane && i < mask.Length; i++)
                if (mask[i] > 0.5 && confidence > scores[offset + i]) scores[offset + i] = confidence;
        }
        return new Tensor<double>(scores, new[] { classes, height, width }).Cast<T>();
    }

    /// <summary>
    /// Instances from an ONNX export's output: a dense class map <c>[(1,) classes, H, W]</c> is decoded as connected
    /// components per class (the decoding these models used before they ran the YOLO head), reduced by mask NMS; any
    /// other layout is rejected.
    /// </summary>
    internal static InstanceSegmentationResult<T> DenseInstances(Tensor<T> output, int classes, int maxInstances,
        double confidence, double nms, string model)
    {
        if (output is null) throw new ArgumentNullException(nameof(output));
        var sw = System.Diagnostics.Stopwatch.StartNew();
        bool dense = (output.Rank == 3 && output.Shape[0] == classes) || (output.Rank == 4 && output.Shape[0] == 1 && output.Shape[1] == classes);
        if (!dense)
            throw new NotSupportedException(
                $"{model} decodes instances from an ONNX export only when it outputs a dense class map [1, {classes}, H, W]; this export " +
                $"outputs [{string.Join(", ", output.Shape.ToArray())}]. Run the native model to decode the YOLO head's boxes and masks.");
        var logits = Common.SegmentationPostProcessing.SingleImageLogits(output, nameof(output));
        var instances = Common.SegmentationPostProcessing.ConnectedComponentInstances(
            logits, classes, maxInstances: maxInstances, minArea: 4, confidenceThreshold: confidence);
        var kept = new List<InstanceMask<T>>();
        while (instances.Count > 0)
        {
            var best = instances[0];
            kept.Add(best);
            instances.RemoveAt(0);
            // Suppressed only above the threshold, as the native path's NMS: at 0, disjoint masks are all kept.
            instances = instances.Where(inst => best.ComputeMaskIoU(inst, NumOps) <= nms).ToList();
        }
        sw.Stop();
        return new InstanceSegmentationResult<T>
        {
            Instances = kept,
            ImageHeight = logits.Shape[1],
            ImageWidth = logits.Shape[2],
            InferenceTime = sw.Elapsed,
        };
    }

    // ops.process_mask(upsample=True): the prototype mix, bilinearly resized to the padded image the network saw
    // (half-pixel centres, as F.interpolate with align_corners=False), read at the original pixels, positive values
    // kept, then cropped to the box. any reports whether a pixel was kept.
    private static Tensor<T> AssembleMask(double[] coefficients, double[] protos, int ph, int pw, int height, int width,
        int paddedHeight, int paddedWidth, BoundingBox<T> box, out bool any)
    {
        any = false;
        int cells = ph * pw;
        var logits = new double[cells];
        for (int k = 0; k < coefficients.Length; k++)
        {
            double c = coefficients[k];
            int offset = k * cells;
            for (int i = 0; i < cells; i++) logits[i] += c * protos[offset + i];
        }
        double x1 = NumOps.ToDouble(box.X1), y1 = NumOps.ToDouble(box.Y1), x2 = NumOps.ToDouble(box.X2), y2 = NumOps.ToDouble(box.Y2);
        var values = new float[height * width];
        double scaleY = (double)ph / paddedHeight, scaleX = (double)pw / paddedWidth;
        for (int y = 0; y < height; y++)
        {
            if (y < y1 || y >= y2) continue;
            double sy = Math.Max(0, (y + 0.5) * scaleY - 0.5);
            int y0 = Math.Min((int)sy, ph - 1), yb = Math.Min(y0 + 1, ph - 1);
            double fy = sy - y0;
            for (int x = 0; x < width; x++)
            {
                if (x < x1 || x >= x2) continue;
                double sx = Math.Max(0, (x + 0.5) * scaleX - 0.5);
                int x0 = Math.Min((int)sx, pw - 1), xb = Math.Min(x0 + 1, pw - 1);
                double fx = sx - x0;
                double v = (1 - fy) * ((1 - fx) * logits[y0 * pw + x0] + fx * logits[y0 * pw + xb])
                    + fy * ((1 - fx) * logits[yb * pw + x0] + fx * logits[yb * pw + xb]);
                if (v > 0)
                {
                    values[y * width + x] = 1f;
                    any = true;
                }
            }
        }
        var typed = new T[values.Length];
        NumOps.FromFloatSpan(values, typed);
        return new Tensor<T>(new[] { height, width }, new Vector<T>(typed));
    }
}
