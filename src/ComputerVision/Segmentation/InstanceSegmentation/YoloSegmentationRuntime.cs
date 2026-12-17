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
internal sealed class YoloSegmentationRuntime<T>
{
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
        return YoloSegmentationTargets.FromInstances(targets, input.Shape[2], input.Shape[3], NumClasses);
    }

    /// <summary>
    /// The training objective: the network's training forward scored by <see cref="Loss"/>, with YOLO26's
    /// one-to-many weight <paramref name="oneToManyWeight"/>.
    /// </summary>
    internal Tensor<T> TrainingObjective(Tensor<T> input, YoloSegmentationTargets targets,
        double oneToManyWeight = YoloSegmentationLoss<T>.InitialOneToManyWeight)
        => Loss.Compute(Network.ForwardTraining(input), targets, out _, oneToManyWeight);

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
    /// </summary>
    internal InstanceSegmentationResult<T> DetectInstances(Tensor<T> image, int maxInstances, double confidence, double iou)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        if (image.Rank == 3) image = image.Reshape(new[] { 1, image.Shape[0], image.Shape[1], image.Shape[2] });
        if (image.Rank != 4 || image.Shape[0] != 1)
            throw new ArgumentException("DetectInstances takes one image, [C, H, W] or [1, C, H, W].", nameof(image));
        int height = image.Shape[2], width = image.Shape[3];
        var (predictions, prototypes) = Run(image);

        int channels = predictions.Shape[1], anchors = predictions.Shape[2], masks = channels - 4 - NumClasses;
        var p = ToFloats(predictions);
        var candidates = new List<(int Anchor, int Class, float Score)>();
        if (Network.CornerBoxes)
        {
            // Detect.get_topk_index: the max_det anchors with the highest class score, then the max_det best
            // (anchor, class) pairs among them; the confidence threshold applies afterwards.
            var best = Enumerable.Range(0, anchors)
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
                float score = p[(4 + bestClass) * anchors + a];
                if (score > confidence) candidates.Add((a, bestClass, score));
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

        var protos = ToFloats(prototypes);
        int ph = prototypes.Shape[2], pw = prototypes.Shape[3];
        var instances = new List<InstanceMask<T>>(kept.Count);
        foreach (var (anchor, detection) in kept)
        {
            var coefficients = new float[masks];
            for (int k = 0; k < masks; k++) coefficients[k] = p[(4 + NumClasses + k) * anchors + anchor];
            var mask = AssembleMask(coefficients, protos, ph, pw, height, width, detection.Box);
            instances.Add(new InstanceMask<T>(detection.Box, mask, detection.ClassId, detection.Confidence));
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

    private static float[] ToFloats(Tensor<T> tensor)
    {
        var values = new float[tensor.Length];
        NumOps.ToFloatSpan(tensor.AsSpan(), values);
        return values;
    }

    private BoundingBox<T> Box(float[] p, int anchors, int a)
    {
        double b0 = p[a], b1 = p[anchors + a], b2 = p[2 * anchors + a], b3 = p[3 * anchors + a];
        var corners = Network.CornerBoxes
            ? (b0, b1, b2, b3)
            : (b0 - b2 / 2, b1 - b3 / 2, b0 + b2 / 2, b1 + b3 / 2);
        return new BoundingBox<T>(NumOps.FromDouble(corners.Item1), NumOps.FromDouble(corners.Item2),
            NumOps.FromDouble(corners.Item3), NumOps.FromDouble(corners.Item4), BoundingBoxFormat.XYXY);
    }

    // ops.process_mask(upsample=True): the prototype mix, bilinearly resized to the image (half-pixel centres, as
    // F.interpolate with align_corners=False), positive values kept, then cropped to the box.
    private static Tensor<T> AssembleMask(float[] coefficients, float[] protos, int ph, int pw, int height, int width, BoundingBox<T> box)
    {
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
        double scaleY = (double)ph / height, scaleX = (double)pw / width;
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
                values[y * width + x] = v > 0 ? 1f : 0f;
            }
        }
        var typed = new T[values.Length];
        NumOps.FromFloatSpan(values, typed);
        return new Tensor<T>(new[] { height, width }, new Vector<T>(typed));
    }
}
