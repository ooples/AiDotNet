using AiDotNet.Augmentation.Image;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection;

/// <summary>The settings a detector was published with, used wherever its options leave a value unset.</summary>
internal sealed class DetectorDefaults
{
    /// <summary>
    /// torchvision 0.29's two-stage detectors (<c>FasterRCNN.__init__</c>: box_score_thresh 0.05, box_nms_thresh 0.5,
    /// box_detections_per_img 100, min_size 800, max_size 1333, ImageNet's mean and std).
    /// </summary>
    internal static readonly DetectorDefaults TorchvisionRcnn = new(0.05, 0.5, 100, 800, 1333, ImageResizeMode.ShortestEdge,
        new[] { 0.485, 0.456, 0.406 }, new[] { 0.229, 0.224, 0.225 });

    /// <summary>MMDetection's two-stage detectors (<c>configs/_base_</c>): torchvision's values, images resized by OpenCV.</summary>
    internal static readonly DetectorDefaults MMDetectionRcnn = new(0.05, 0.5, 100, 800, 1333, ImageResizeMode.ShortestEdge,
        TorchvisionRcnn.Mean, TorchvisionRcnn.Std, PixelInterpolation.OpenCv);

    /// <summary>Detectron2's two-stage detectors (<c>config/defaults.py</c>): the mean is subtracted from 0 to 255 pixels without
    /// scaling them, and images are resized by Pillow.</summary>
    internal static readonly DetectorDefaults Detectron2Rcnn = new(0.05, 0.5, 100, 800, 1333, ImageResizeMode.ShortestEdge,
        TorchvisionRcnn.Mean, new[] { 1.0 / 255, 1.0 / 255, 1.0 / 255 }, PixelInterpolation.Pillow);

    /// <summary>
    /// The authors' DETR (datasets/coco.py and notebooks/detr_demo.ipynb): shortest side 800, longest at most 1333, resized by
    /// Pillow, ImageNet's mean and std, scores above 0.7, no padding and one detection per query without suppression.
    /// </summary>
    internal static readonly DetectorDefaults Detr = new(0.7, 1.0, int.MaxValue, 800, 1333, ImageResizeMode.ShortestEdge,
        TorchvisionRcnn.Mean, TorchvisionRcnn.Std, PixelInterpolation.PillowUnpadded);

    /// <summary>
    /// RT-DETR's authors (rtdetr_pytorch: configs/rtdetr/include/dataloader.yml, tools/infer.py): stretched to 640x640 by Pillow,
    /// pixels only divided by 255, scores above 0.6, the 300 best pairs of query and class, no suppression.
    /// </summary>
    internal static readonly DetectorDefaults RtDetr = new(0.6, 1.0, 300, 640, 640, ImageResizeMode.Stretch,
        interpolation: PixelInterpolation.Pillow, averagesWeights: true);

    /// <summary>
    /// DINO's authors (config/DINO, inference_and_visualization.ipynb): DETR's resizing and normalization, scores above 0.3, the
    /// 300 best pairs of query and class, no suppression.
    /// </summary>
    internal static readonly DetectorDefaults Dino = new(0.3, 1.0, 300, 800, 1333, ImageResizeMode.ShortestEdge,
        TorchvisionRcnn.Mean, TorchvisionRcnn.Std, PixelInterpolation.PillowUnpadded);

    internal DetectorDefaults(double confidence, double nms, int maxDetections, int inputHeight, int inputWidth, ImageResizeMode resize,
        double[]? mean = null, double[]? std = null,
        PixelInterpolation interpolation = PixelInterpolation.Exact, bool averagesWeights = false)
    {
        Interpolation = interpolation;
        AveragesWeights = averagesWeights;
        Mean = mean;
        Std = std;
        Confidence = confidence;
        Nms = nms;
        MaxDetections = maxDetections;
        InputHeight = inputHeight;
        InputWidth = inputWidth;
        Resize = resize;
    }

    internal double Confidence { get; }
    internal double Nms { get; }
    internal int MaxDetections { get; }
    internal int InputHeight { get; }
    internal int InputWidth { get; }
    internal ImageResizeMode Resize { get; }
    internal double[]? Mean { get; }
    internal double[]? Std { get; }

    /// <summary>
    /// How <see cref="ImageResizeMode.ShortestEdge"/> and <see cref="ImageResizeMode.Stretch"/> resize the image; Stretch reads
    /// <see cref="PixelInterpolation.Exact"/> as OpenCV's resize.
    /// </summary>
    internal PixelInterpolation Interpolation { get; }

    /// <summary>Whether the published training keeps a moving average of the weights.</summary>
    internal bool AveragesWeights { get; }
}

/// <summary>The bilinear resize of a reference implementation.</summary>
internal enum PixelInterpolation
{
    /// <summary>Floating-point interpolation (torchvision).</summary>
    Exact,

    /// <summary><c>cv2.resize</c> of 8-bit images (MMDetection).</summary>
    OpenCv,

    /// <summary>Pillow's antialiased resize of 8-bit images (Detectron2).</summary>
    Pillow,

    /// <summary>The same resize with DETR's rounding of the sides, and no padding to a multiple of the stride.</summary>
    PillowUnpadded,
}

/// <summary>
/// The resize and padding a detector applies to an image of one size, and its inverse for the detected boxes.
/// </summary>
/// <remarks>
/// Everything follows from the image size, so post-processing rebuilds the transform the pre-processing used.
/// </remarks>
internal readonly struct DetectionImageTransform
{
    private const int Stride = 32;

    private readonly int _imageHeight, _imageWidth;

    private readonly PixelInterpolation _interpolation;

    /// <summary>The image's size after the resize, before padding.</summary>
    internal int ResizedHeight { get; }

    /// <inheritdoc cref="ResizedHeight"/>
    internal int ResizedWidth { get; }

    /// <summary>The rows added below the resized image.</summary>
    internal int Bottom { get; }

    /// <summary>The columns added to its right.</summary>
    internal int Right { get; }

    private DetectionImageTransform(int imageHeight, int imageWidth, int resizedHeight, int resizedWidth,
        int bottom, int right, PixelInterpolation interpolation = PixelInterpolation.OpenCv)
    {
        _interpolation = interpolation;
        (_imageHeight, _imageWidth) = (imageHeight, imageWidth);
        (ResizedHeight, ResizedWidth) = (resizedHeight, resizedWidth);
        (Bottom, Right) = (bottom, right);
    }

    /// <summary>
    /// The transform of an image into an input size, which <see cref="ImageResizeMode.Stretch"/> first rounds up to a multiple of the stride.
    /// <see cref="ImageResizeMode.ShortestEdge"/> is torchvision's <c>GeneralizedRCNNTransform</c>, which rounds the sides
    /// down, or with another <paramref name="interpolation"/> MMDetection's or Detectron2's resize, which round them.
    /// </summary>
    internal static DetectionImageTransform Create(ImageResizeMode mode, int imageHeight, int imageWidth, int inputHeight, int inputWidth,
        PixelInterpolation interpolation = PixelInterpolation.Exact)
    {
        if (imageHeight <= 0 || imageWidth <= 0)
            throw new ArgumentException($"A detector needs a nonempty image; got {imageHeight}x{imageWidth}.");

        if (mode == ImageResizeMode.ShortestEdge && interpolation == PixelInterpolation.PillowUnpadded)
        {
            // get_size_with_aspect_ratio in DETR's datasets/transforms.py: the shortest side is exact, the other rounded down.
            int shortest = Math.Min(imageHeight, imageWidth), longest = Math.Max(imageHeight, imageWidth), side = inputHeight;
            if ((double)longest / shortest * side > inputWidth) side = Math.Max((int)Math.Round((double)inputWidth * shortest / longest), 1);
            int other = (int)((long)side * longest / shortest);
            return imageWidth < imageHeight
                ? new DetectionImageTransform(imageHeight, imageWidth, other, side, 0, 0, interpolation)
                : new DetectionImageTransform(imageHeight, imageWidth, side, other, 0, 0, interpolation);
        }

        if (mode == ImageResizeMode.ShortestEdge)
        {
            double scale = Math.Min((double)inputHeight / Math.Min(imageHeight, imageWidth),
                (double)inputWidth / Math.Max(imageHeight, imageWidth));
            double rounding = interpolation == PixelInterpolation.Exact ? 0.0 : 0.5;
            int scaledHeight = Math.Max((int)Math.Floor((imageHeight * scale) + rounding), 1);
            int scaledWidth = Math.Max((int)Math.Floor((imageWidth * scale) + rounding), 1);
            return new DetectionImageTransform(imageHeight, imageWidth, scaledHeight, scaledWidth,
                RoundUp(scaledHeight) - scaledHeight, RoundUp(scaledWidth) - scaledWidth, interpolation);
        }

        if (mode != ImageResizeMode.Stretch)
            throw new ArgumentOutOfRangeException(nameof(mode), mode, "Unknown image resize mode.");
        return new DetectionImageTransform(imageHeight, imageWidth, RoundUp(inputHeight), RoundUp(inputWidth), 0, 0,
            interpolation == PixelInterpolation.Exact ? PixelInterpolation.OpenCv : interpolation);
    }

    /// <summary>
    /// CRAFT's resize: the image grows by <paramref name="magnification"/>, but its longer side to no more than
    /// <paramref name="longestSide"/>, and both sides are rounded down.
    /// </summary>
    internal static DetectionImageTransform CreateMagnified(int imageHeight, int imageWidth, double magnification, int longestSide)
    {
        if (imageHeight <= 0 || imageWidth <= 0)
            throw new ArgumentException($"A detector needs a nonempty image; got {imageHeight}x{imageWidth}.");
        int longer = Math.Max(imageHeight, imageWidth);
        double ratio = Math.Min(magnification * longer, longestSide) / longer;
        int height = Math.Max((int)(imageHeight * ratio), 1), width = Math.Max((int)(imageWidth * ratio), 1);
        return new DetectionImageTransform(imageHeight, imageWidth, height, width, RoundUp(height) - height, RoundUp(width) - width);
    }

    private static int RoundUp(int size) => checked((size + Stride - 1) / Stride * Stride);

    /// <summary>Resizes and pads a <c>[B, C, H, W]</c> image with values in 0..255.</summary>
    internal Tensor<T> Apply<T>(Tensor<T> image, double paddingValue)
        => Pad(Resize(image), paddingValue);

    /// <summary>Resizes a <c>[B, C, H, W]</c> image without padding it.</summary>
    internal Tensor<T> Resize<T>(Tensor<T> image)
        => _interpolation switch
        {
            PixelInterpolation.OpenCv => CvTensorOps<T>.ResizePixels(image, ResizedHeight, ResizedWidth),
            PixelInterpolation.Pillow or PixelInterpolation.PillowUnpadded => CvTensorOps<T>.ResizePillow(image, ResizedHeight, ResizedWidth),
            _ => CvTensorOps<T>.ResizeBilinearHalfPixel(image, ResizedHeight, ResizedWidth),
        };

    /// <summary>Pads a resized image at the bottom and the right with a constant.</summary>
    internal Tensor<T> Pad<T>(Tensor<T> image, double value) => CvTensorOps<T>.PadConstant(image, 0, Bottom, 0, Right, value);

    /// <summary>Maps a box from network-input pixels to the image, each axis by its own ratio (torchvision <c>resize_boxes</c>), and clips it.</summary>
    internal (double X1, double Y1, double X2, double Y2) ToImage(double x1, double y1, double x2, double y2)
    {
        double gainX = (double)ResizedWidth / _imageWidth, gainY = (double)ResizedHeight / _imageHeight;
        return (Clip(x1 / gainX, _imageWidth), Clip(y1 / gainY, _imageHeight),
            Clip(x2 / gainX, _imageWidth), Clip(y2 / gainY, _imageHeight));
    }

    /// <summary>Maps a box given by its center and size as fractions of the network input to the image, without clipping it.</summary>
    internal (double X1, double Y1, double X2, double Y2) ToImageUnclipped(double centerX, double centerY, double width, double height)
    {
        double inputWidth = ResizedWidth + Right, inputHeight = ResizedHeight + Bottom;
        double scaleX = (double)_imageWidth / ResizedWidth, scaleY = (double)_imageHeight / ResizedHeight;
        double x = centerX * inputWidth * scaleX, halfWidth = width * inputWidth * scaleX / 2;
        double y = centerY * inputHeight * scaleY, halfHeight = height * inputHeight * scaleY / 2;
        return (x - halfWidth, y - halfHeight, x + halfWidth, y + halfHeight);
    }

    /// <summary>A box in the model's numeric type.</summary>
    internal static BoundingBox<T> CreateBox<T>(double x1, double y1, double x2, double y2)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        return new BoundingBox<T>(ops.FromDouble(x1), ops.FromDouble(y1), ops.FromDouble(x2), ops.FromDouble(y2));
    }

    /// <summary>A scored box in the model's numeric type.</summary>
    internal static Detection<T> CreateDetection<T>(double x1, double y1, double x2, double y2, int classId, double score, string? className = null)
        => new(CreateBox<T>(x1, y1, x2, y2), classId, MathHelper.GetNumericOperations<T>().FromDouble(score), className);

    private static double Clip(double value, int size) => Math.Min(Math.Max(value, 0.0), size);
}
