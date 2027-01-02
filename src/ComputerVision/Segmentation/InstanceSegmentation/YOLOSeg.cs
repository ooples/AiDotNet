using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.Necks;
using AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;
using AiDotNet.ComputerVision.Detection.PostProcessing;
using AiDotNet.Extensions;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;

/// <summary>
/// YOLOv8-Seg for instance segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> YOLOv8-Seg extends YOLOv8 detection with a segmentation head.
/// It uses prototype masks and per-instance coefficients for efficient mask prediction.
/// This is much faster than Mask R-CNN while maintaining good quality.</para>
///
/// <para>Key features:
/// - Single-stage detection + segmentation
/// - Prototype-based mask assembly
/// - Shared backbone with detection head
/// - Real-time performance
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.Medium)]
[ResearchPaper("YOLOv8", "https://github.com/ultralytics/ultralytics")]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
public partial class YOLOSeg<T> : InstanceSegmenterBase<T>
{
    private readonly CSPDarknet<T> _backbone;
    private readonly PANet<T> _neck;
    private readonly YOLOHead<T> _detectionHead;
    private readonly PrototypeMaskHead<T> _protoHead;
    private readonly Dense<T> _coeffHead;
    private readonly int _numPrototypes;

    /// <inheritdoc/>
    public override string Name => "YOLOv8-Seg";

    /// <summary>
    /// Creates a new YOLOv8-Seg model.
    /// </summary>
    public YOLOSeg(InstanceSegmentationOptions<T> options) : base(options)
    {
        _numPrototypes = 32;

        // CSPDarknet backbone (depth=1.0, width=1.0)
        _backbone = new CSPDarknet<T>();

        // PANet neck — CSPDarknet extracts multi-scale features (P3/8, P4/16, P5/32) with channels [128, 256, 512]
        _neck = new PANet<T>(new[] { 128, 256, 512 }, 256);

        // Detection head (YOLO-style) - takes int[] inputChannels, numClasses, numAnchors
        _detectionHead = new YOLOHead<T>(new[] { 256, 256, 256 }, options.NumClasses, 3);

        // Prototype head
        _protoHead = new PrototypeMaskHead<T>(256, _numPrototypes);

        // Coefficient prediction head (one set per detection)
        _coeffHead = new Dense<T>(256 * 5 * 5, _numPrototypes);

        // Start sub-networks in inference mode so Predict and shape probing use running statistics,
        // matching ResNet and ObjectDetectorBase; Train switches them to training mode per step.
        _backbone.SetTrainingMode(false);
        _neck.SetTrainingMode(false);
    }

    private protected override void SetTrainingModeCore(bool training)
    {
        base.SetTrainingModeCore(training);
        _backbone.SetTrainingMode(training);
        _neck.SetTrainingMode(training);
    }

    /// <inheritdoc/>
    /// <remarks>Heads, in order: the mask prototypes from P3, then the detection head's per-level predictions.</remarks>
    protected override List<Tensor<T>> Forward(Tensor<T> input)
    {
        var neckFeatures = _neck.Forward(_backbone.ExtractFeatures(input));
        var heads = new List<Tensor<T>> { _protoHead.GeneratePrototypes(neckFeatures[0]) };
        heads.AddRange(_detectionHead.Forward(neckFeatures));
        return heads;
    }

    /// <inheritdoc/>
    protected override void MaterializeAuxiliaryHeads()
        => _coeffHead.Forward(new Tensor<T>(new[] { 1, _coeffHead.InputSize }));

    /// <inheritdoc/>
    public override InstanceSegmentationResult<T> Segment(Tensor<T> image)
    {
        var startTime = DateTime.UtcNow;

        int imageHeight = image.Shape[2];
        int imageWidth = image.Shape[3];

        // Extract backbone features
        var backboneFeatures = _backbone.ExtractFeatures(image);

        // Apply neck
        var neckFeatures = _neck.Forward(backboneFeatures);

        // Generate prototypes from P3 (highest resolution)
        var prototypes = _protoHead.GeneratePrototypes(neckFeatures[0]);
        int protoH = prototypes.Shape[2];
        int protoW = prototypes.Shape[3];

        // Detection forward pass
        var (bboxes, scores, labels) = DetectObjects(neckFeatures, imageHeight, imageWidth);

        // Assemble instance masks
        var instances = new List<InstanceMask<T>>();
        double confidenceThreshold = NumOps.ToDouble(Options.ConfidenceThreshold);
        int count = Math.Min(bboxes.Count, Options.MaxDetections);
        T[] scoresT = Array.Empty<T>();
        if (count > 0)
        {
            var scoreSlice = new double[count];
            for (int i = 0; i < count; i++)
            {
                scoreSlice[i] = scores[i];
            }

            using var scoreTensor = AiDotNetEngine.Current.TensorCast<double, T>(
                new Tensor<double>(scoreSlice, new[] { count }));
            scoresT = scoreTensor.ToArray();
        }

        for (int i = 0; i < count; i++)
        {
            var box = bboxes[i];
            int classId = labels[i];
            double confidence = scores[i];

            if (confidence < confidenceThreshold)
                continue;

            // Get RoI features for coefficient prediction
            var roiFeatures = ExtractRoIFeatures(neckFeatures[0], box, imageHeight, imageWidth);
            var flatFeatures = Flatten(roiFeatures);

            // Predict mask coefficients
            // Raw, signed coefficients: the mask is sigmoid(sum_k c_k P_k) (ultralytics process_mask), so a
            // coefficient may subtract a prototype. Squashing them into (0, 1) first would forbid that.
            var coefficients = _coeffHead.Forward(flatFeatures);

            // Assemble mask from prototypes
            var mask = AssembleInstanceMask(prototypes, coefficients);

            // Crop mask to bounding box and resize to image size
            var croppedMask = CropMaskToBoxProto(mask, box, protoH, protoW, imageHeight, imageWidth);
            var fullMask = new Tensor<T>(new[] { imageHeight, imageWidth });
            PasteMask(fullMask, croppedMask, box, imageHeight, imageWidth);

            // Binarize
            var binaryMask = BinarizeMask(fullMask, Options.MaskThreshold);

            instances.Add(new InstanceMask<T>(box, binaryMask, classId, scoresT[i]));
        }

        // Apply mask NMS
        instances = ApplyMaskNMS(instances, NumOps.ToDouble(Options.NmsThreshold));

        return new InstanceSegmentationResult<T>
        {
            Instances = instances,
            InferenceTime = DateTime.UtcNow - startTime,
            ImageWidth = imageWidth,
            ImageHeight = imageHeight
        };
    }

    /// <summary>
    /// The instance mask <c>sigmoid(sum_k c_k P_k)</c> from the raw coefficient row <c>[1, K]</c> (ultralytics
    /// <c>process_mask</c>). The coefficients are used as predicted, signed, with no activation of their own.
    /// </summary>
    internal Tensor<T> AssembleInstanceMask(Tensor<T> prototypes, Tensor<T> coefficients)
        => _protoHead.AssembleMask(prototypes, Engine.Reshape(coefficients, new[] { _numPrototypes }));

    private (List<BoundingBox<T>> boxes, List<double> scores, List<int> labels) DetectObjects(
        List<Tensor<T>> neckFeatures, int imageHeight, int imageWidth)
    {
        var allBoxes = new List<(BoundingBox<T> box, double score, int label)>();

        int[] strides = { 8, 16, 32 };

        // Forward all features through detection head
        var allPreds = _detectionHead.Forward(neckFeatures);
        int levels = Math.Min(neckFeatures.Count, allPreds.Count);
        var levelPreds = allPreds.Take(levels).ToList();
        var levelStrides = Enumerable.Range(0, levels).Select(l => strides[Math.Min(l, strides.Length - 1)]).ToArray();

        // Decode with the head's own (tx, ty, tw, th, obj, cls...) layout over every anchor, exactly as
        // YOLOHead.DecodeOutputs does for the detectors; Segment handles one image, so take batch item 0.
        var decoded = _detectionHead.DecodeOutputs(levelPreds, levelStrides, imageHeight, imageWidth);
        double threshold = NumOps.ToDouble(Options.ConfidenceThreshold);
        if (decoded.Count > 0)
        {
            var (decodedBoxes, decodedScores, classIds) = decoded[0];
            var typedBoxes = new T[decodedBoxes.Length];
            NumOps.FromFloatSpan(decodedBoxes, typedBoxes);
            for (int k = 0; k < decodedScores.Length; k++)
            {
                if (decodedScores[k] < threshold) continue;
                var box = new BoundingBox<T>(
                    typedBoxes[4 * k], typedBoxes[4 * k + 1], typedBoxes[4 * k + 2], typedBoxes[4 * k + 3],
                    BoundingBoxFormat.XYXY);
                allBoxes.Add((box, decodedScores[k], classIds[k]));
            }
        }

        // NMS
        var nmsResult = ApplyNMS(allBoxes, NumOps.ToDouble(Options.NmsThreshold));

        var boxes = nmsResult.Select(r => r.box).ToList();
        var scores = nmsResult.Select(r => r.score).ToList();
        var labels = nmsResult.Select(r => r.label).ToList();

        return (boxes, scores, labels);
    }

    private List<(BoundingBox<T> box, double score, int label)> ApplyNMS(
        List<(BoundingBox<T> box, double score, int label)> detections, double iouThreshold)
    {
        var sorted = detections.OrderByDescending(d => d.score).ToList();
        var keep = new List<(BoundingBox<T> box, double score, int label)>();

        while (sorted.Count > 0)
        {
            var best = sorted[0];
            keep.Add(best);
            sorted.RemoveAt(0);

            sorted = sorted.Where(d =>
            {
                if (d.label != best.label)
                    return true;

                double iou = ComputeBoxIoU(best.box, d.box);
                return iou < iouThreshold;
            }).ToList();
        }

        return keep;
    }

    private double ComputeBoxIoU(BoundingBox<T> a, BoundingBox<T> b)
    {
        double x1 = Math.Max(NumOps.ToDouble(a.X1), NumOps.ToDouble(b.X1));
        double y1 = Math.Max(NumOps.ToDouble(a.Y1), NumOps.ToDouble(b.Y1));
        double x2 = Math.Min(NumOps.ToDouble(a.X2), NumOps.ToDouble(b.X2));
        double y2 = Math.Min(NumOps.ToDouble(a.Y2), NumOps.ToDouble(b.Y2));

        double intersection = Math.Max(0, x2 - x1) * Math.Max(0, y2 - y1);

        double areaA = (NumOps.ToDouble(a.X2) - NumOps.ToDouble(a.X1)) *
                       (NumOps.ToDouble(a.Y2) - NumOps.ToDouble(a.Y1));
        double areaB = (NumOps.ToDouble(b.X2) - NumOps.ToDouble(b.X1)) *
                       (NumOps.ToDouble(b.Y2) - NumOps.ToDouble(b.Y1));

        double union = areaA + areaB - intersection;

        return union > 0 ? intersection / union : 0;
    }

    internal Tensor<T> ExtractRoIFeatures(Tensor<T> features, BoundingBox<T> box, int imageHeight, int imageWidth)
    {
        int channels = features.Shape[1];
        int featH = features.Shape[2];
        int featW = features.Shape[3];
        int poolSize = 5;

        // Map box to feature space. The boxes are in the pixels of the image Segment was given (it does not resize),
        // so scale by that image's size, not by Options.InputSize.
        double scaleH = (double)featH / imageHeight;
        double scaleW = (double)featW / imageWidth;

        double x1 = NumOps.ToDouble(box.X1) * scaleW;
        double y1 = NumOps.ToDouble(box.Y1) * scaleH;
        double x2 = NumOps.ToDouble(box.X2) * scaleW;
        double y2 = NumOps.ToDouble(box.Y2) * scaleH;

        double binH = (y2 - y1) / poolSize;
        double binW = (x2 - x1) / poolSize;

        // The sampled row depends only on ph and the column only on pw, so the pool is two index selects
        // on the first batch item.
        var rows = new int[poolSize];
        var cols = new int[poolSize];
        for (int bin = 0; bin < poolSize; bin++)
        {
            double sampY = y1 + (bin + 0.5) * binH;
            double sampX = x1 + (bin + 0.5) * binW;
            rows[bin] = MathHelper.Clamp((int)sampY, 0, featH - 1);
            cols[bin] = MathHelper.Clamp((int)sampX, 0, featW - 1);
        }

        var first = Engine.TensorSlice(features, new[] { 0, 0, 0, 0 }, new[] { 1, channels, featH, featW });
        var pooledRows = Engine.TensorIndexSelect(first, new Tensor<int>(new[] { poolSize }, new Vector<int>(rows)), 2);
        return Engine.TensorIndexSelect(pooledRows, new Tensor<int>(new[] { poolSize }, new Vector<int>(cols)), 3);
    }

    private Tensor<T> Flatten(Tensor<T> input)
    {
        int total = input.Length;
        var output = new Tensor<T>(new[] { 1, total });
        input.AsSpan().CopyTo(output.AsWritableSpan());
        return output;
    }

    private Tensor<T> CropMaskToBoxProto(Tensor<T> mask, BoundingBox<T> box,
        int protoH, int protoW, int imageH, int imageW)
    {
        // Map box to prototype space
        double scaleH = (double)protoH / imageH;
        double scaleW = (double)protoW / imageW;

        int x1 = Math.Max(0, (int)(NumOps.ToDouble(box.X1) * scaleW));
        int y1 = Math.Max(0, (int)(NumOps.ToDouble(box.Y1) * scaleH));
        int x2 = Math.Min(protoW, (int)(NumOps.ToDouble(box.X2) * scaleW));
        int y2 = Math.Min(protoH, (int)(NumOps.ToDouble(box.Y2) * scaleH));

        int cropW = Math.Max(1, x2 - x1);
        int cropH = Math.Max(1, y2 - y1);

        var cropped = new Tensor<T>(new[] { cropH, cropW });

        // Cells that fall outside the mask stay zero; the rest are one contiguous window of it.
        int copyH = Math.Min(cropH, mask.Shape[0] - y1);
        int copyW = Math.Min(cropW, mask.Shape[1] - x1);
        if (copyH <= 0 || copyW <= 0)
            return cropped;

        var inside = Engine.TensorSlice(mask, new[] { y1, x1 }, new[] { copyH, copyW });
        return Engine.TensorSetSlice(cropped, inside, new[] { 0, 0 });
    }

    private void PasteMask(Tensor<T> fullMask, Tensor<T> croppedMask, BoundingBox<T> box,
        int imageH, int imageW)
    {
        int x1 = Math.Max(0, (int)NumOps.ToDouble(box.X1));
        int y1 = Math.Max(0, (int)NumOps.ToDouble(box.Y1));
        int x2 = Math.Min(imageW, (int)NumOps.ToDouble(box.X2));
        int y2 = Math.Min(imageH, (int)NumOps.ToDouble(box.Y2));

        int boxW = x2 - x1;
        int boxH = y2 - y1;

        if (boxW <= 0 || boxH <= 0)
            return;

        // Resize cropped mask to box size, then write it into the box one row at a time (bulk row copies).
        var resized = ResizeMask(croppedMask, boxH, boxW);
        var source = resized.AsSpan();
        var destination = fullMask.AsWritableSpan();
        int stride = fullMask.Shape[1];
        for (int h = 0; h < boxH; h++)
        {
            source.Slice(h * boxW, boxW).CopyTo(destination.Slice(((y1 + h) * stride) + x1, boxW));
        }
    }

    /// <inheritdoc/>
    public override long GetParameterCount()
    {
        return _backbone.GetParameterCount() +
               _neck.GetParameterCount() +
               _detectionHead.GetParameterCount() +
               _protoHead.GetParameterCount() +
               _coeffHead.GetParameterCount();
    }

    /// <inheritdoc/>
    public override async Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default)
    {
        byte[] data;
        if (pathOrUrl.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
            pathOrUrl.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
        {
            using var download = AiDotNet.Helpers.SharedHttp.WithTimeout(AiDotNet.Helpers.SharedHttp.DefaultTimeout, cancellationToken);
            data = await SharedHttp.Downloads.GetByteArrayWithCancellationAsync(pathOrUrl, download.Token).ConfigureAwait(false);
        }
        else
        {
            // Use Task.Run for net471 compatibility (ReadAllBytesAsync not available)
            data = await Task.Run(() => File.ReadAllBytes(pathOrUrl), cancellationToken).ConfigureAwait(false);
        }

        using var stream = new MemoryStream(data);
        using var reader = new BinaryReader(stream);

        // Read and verify header
        int magic = reader.ReadInt32();
        if (magic != 0x594F5347) // "YOSG" in ASCII
        {
            throw new InvalidDataException($"Invalid YOLOSeg model file. Expected magic 0x594F5347, got 0x{magic:X8}");
        }

        int version = reader.ReadInt32();
        if (version != 1)
        {
            throw new InvalidDataException($"Unsupported YOLOSeg model version: {version}");
        }

        string name = reader.ReadString();
        int numPrototypes = reader.ReadInt32();

        if (name != Name)
        {
            throw new InvalidOperationException(
                $"YOLOSeg configuration mismatch. Expected name={Name}, got {name}");
        }

        if (numPrototypes != _numPrototypes)
        {
            throw new InvalidOperationException(
                $"YOLOSeg configuration mismatch. Expected numPrototypes={_numPrototypes}, got {numPrototypes}");
        }

        // Read component weights
        _backbone.ReadParameters(reader);
        _neck.ReadParameters(reader);
        _detectionHead.ReadParameters(reader);
        _protoHead.ReadParameters(reader);
        _coeffHead.ReadParameters(reader);
    }

    /// <inheritdoc/>
    public override void SaveWeights(string path)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);

        // Write header
        writer.Write(0x594F5347); // "YOSG" in ASCII
        writer.Write(1); // Version 1
        writer.Write(Name);
        writer.Write(_numPrototypes);

        // Write component weights
        _backbone.WriteParameters(writer);
        _neck.WriteParameters(writer);
        _detectionHead.WriteParameters(writer);
        _protoHead.WriteParameters(writer);
        _coeffHead.WriteParameters(writer);
    }
}
