using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.Image;

/// <summary>
/// Preprocesses images for CLIP (Contrastive Language-Image Pre-training) models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// CLIP models expect images to be preprocessed in a specific way:
/// 1. Resize to a square size (typically 224x224 or 336x336)
/// 2. Normalize pixel values using ImageNet mean and standard deviation
/// 3. Convert to tensor format [channels, height, width]
/// </para>
/// <para><b>For Beginners:</b> Before CLIP can "see" an image, it needs to be prepared:
///
/// 1. <b>Resize</b>: Images come in all sizes (1000x2000, 50x50, etc.)
///    CLIP expects a specific size (like 224x224 pixels).
///
/// 2. <b>Normalize</b>: Pixel values (0-255) are scaled and shifted using
///    standard values from ImageNet dataset. This helps the model work consistently.
///
/// 3. <b>Format</b>: The image is arranged as [R, G, B] channels first,
///    then height and width. This is called "channels-first" format.
///
/// Example:
/// - Original: 1920x1080 photo with RGB values 0-255
/// - After preprocessing: 224x224 tensor with normalized values around [-2, 2]
/// </para>
/// </remarks>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ClipImagePreprocessor<T>
{
    /// <summary>
    /// The numeric operations helper for type T.
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// The computational engine for tensor operations.
    /// </summary>
    private readonly IEngine _engine;

    /// <summary>
    /// The target image size (height and width).
    /// </summary>
    private readonly int _imageSize;

    /// <summary>
    /// The normalization mean values for RGB channels (ImageNet standard).
    /// </summary>
    private readonly T[] _mean;

    /// <summary>
    /// The normalization standard deviation values for RGB channels (ImageNet standard).
    /// </summary>
    private readonly T[] _std;

    /// <summary>
    /// Gets the target image size.
    /// </summary>
    public int ImageSize => _imageSize;

    /// <summary>
    /// Initializes a new instance of the ClipImagePreprocessor class.
    /// </summary>
    /// <param name="imageSize">The target image size (default: 224 for CLIP ViT-B/32).</param>
    /// <param name="mean">The normalization mean values for RGB. If null, uses ImageNet mean.</param>
    /// <param name="std">The normalization std values for RGB. If null, uses ImageNet std.</param>
    /// <remarks>
    /// <para>
    /// The default normalization values are from ImageNet:
    /// - Mean: [0.48145466, 0.4578275, 0.40821073]
    /// - Std: [0.26862954, 0.26130258, 0.27577711]
    /// These are the standard values used by OpenAI's CLIP models.
    /// </para>
    /// <para><b>For Beginners:</b> You usually don't need to change the default values.
    ///
    /// The mean and std values are "magic numbers" that were calculated from
    /// millions of images in the ImageNet dataset. Using them helps CLIP
    /// process images consistently with how it was trained.
    ///
    /// Common image sizes:
    /// - 224: Standard CLIP (ViT-B/32, RN50)
    /// - 336: Higher resolution CLIP (ViT-L/14@336px)
    /// </para>
    /// </remarks>
    public ClipImagePreprocessor(
        int imageSize = 224,
        T[]? mean = null,
        T[]? std = null)
    {
        if (imageSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(imageSize), "Image size must be positive.");

        _numOps = MathHelper.GetNumericOperations<T>();
        _engine = AiDotNetEngine.Current;
        _imageSize = imageSize;

        // ImageNet normalization values (OpenAI CLIP standard)
        _mean = mean ?? new T[]
        {
            _numOps.FromDouble(0.48145466),
            _numOps.FromDouble(0.4578275),
            _numOps.FromDouble(0.40821073)
        };

        _std = std ?? new T[]
        {
            _numOps.FromDouble(0.26862954),
            _numOps.FromDouble(0.26130258),
            _numOps.FromDouble(0.27577711)
        };

        if (_mean.Length != 3 || _std.Length != 3)
            throw new ArgumentException("Mean and std must have exactly 3 values (RGB).");
    }

    /// <summary>
    /// Preprocesses an image for CLIP input.
    /// </summary>
    /// <param name="image">The input image tensor with shape [height, width, channels] or [channels, height, width].</param>
    /// <returns>A normalized tensor with shape [3, ImageSize, ImageSize].</returns>
    /// <remarks>
    /// <para>
    /// The preprocessing pipeline:
    /// 1. Detect input format (HWC or CHW)
    /// 2. Resize to target size using bilinear interpolation
    /// 3. Normalize each channel: (pixel - mean) / std
    /// 4. Convert to channels-first format if needed
    /// </para>
    /// <para><b>For Beginners:</b> This method takes any image and prepares it for CLIP.
    ///
    /// Input can be:
    /// - Any size (will be resized to 224x224 or your chosen size)
    /// - Any format (height-width-channels or channels-height-width)
    /// - Values 0-255 (standard image) or 0-1 (normalized)
    ///
    /// Output is always:
    /// - Size: [3, 224, 224] (or your chosen size)
    /// - Format: Channels-first (RGB)
    /// - Values: Normalized using ImageNet statistics
    /// </para>
    /// </remarks>
    public Tensor<T> Preprocess(Tensor<T> image)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));

        // Validate and detect input format
        if (image.Shape.Length < 2 || image.Shape.Length > 4)
            throw new ArgumentException($"Image must have 2-4 dimensions, got {image.Shape.Length}.");

        // Handle different input formats
        Tensor<T> processed;
        if (image.Shape.Length == 2)
        {
            // Grayscale [H, W] -> expand to [1, H, W]
            processed = ExpandGrayscale(image);
        }
        else if (image.Shape.Length == 3)
        {
            // Could be [H, W, C] or [C, H, W]
            processed = NormalizeFormat(image);
        }
        else // 4 dimensions [N, C, H, W] or [N, H, W, C]
        {
            // Take first image from batch
            processed = ExtractFirstImage(image);
        }

        // Resize to target size
        if (processed.Shape[1] != _imageSize || processed.Shape[2] != _imageSize)
        {
            processed = Resize(processed, _imageSize, _imageSize);
        }

        // Normalize pixel values
        processed = NormalizePixels(processed);

        return processed;
    }

    /// <summary>
    /// Preprocesses a batch of images for CLIP input.
    /// </summary>
    /// <param name="images">The input images.</param>
    /// <returns>A batch of normalized tensors.</returns>
    public IEnumerable<Tensor<T>> PreprocessBatch(IEnumerable<Tensor<T>> images)
    {
        if (images == null)
            throw new ArgumentNullException(nameof(images));

        return images.Select(Preprocess);
    }

    /// <summary>
    /// Expands a grayscale image to 3 channels by repeating.
    /// </summary>
    private Tensor<T> ExpandGrayscale(Tensor<T> grayscale)
    {
        int height = grayscale.Shape[0];
        int width = grayscale.Shape[1];
        var expanded = _engine.Reshape(grayscale, new[] { 1, height, width });
        return _engine.Concat(new[] { expanded, expanded, expanded }, axis: 0);
    }

    /// <summary>
    /// Normalizes the tensor format to channels-first [C, H, W].
    /// </summary>
    private Tensor<T> NormalizeFormat(Tensor<T> image)
    {
        int dim0 = image.Shape[0];
        int dim2 = image.Shape[2];

        // Heuristic: if last dimension is 3 or 4, it's probably [H, W, C]
        // Otherwise assume [C, H, W]
        if (dim2 == 3 || dim2 == 4)
        {
            // [H, W, C] -> [C, H, W]
            var chw = _engine.TensorPermute(image, new[] { 2, 0, 1 });
            return dim2 > 3 ? TakeFirstChannels(chw, 3) : chw;
        }
        else
        {
            // Already [C, H, W], ensure 3 channels
            if (dim0 == 1)
            {
                // Single channel -> expand to 3
                return ExpandSingleChannel(image);
            }
            else if (dim0 > 3)
            {
                // Too many channels -> take first 3
                return TakeFirstChannels(image, 3);
            }
            else if (dim0 != 3)
            {
                throw new ArgumentException(
                    $"Unsupported channel count {dim0}. Expected 1, 3, or more channels for CLIP image preprocessing.",
                    nameof(image));
            }
            return image;
        }
    }

    /// <summary>
    /// Extracts the first image from a batch and normalizes to channels-first [C, H, W].
    /// Supports [N, C, H, W] and [N, H, W, C] batch formats.
    /// </summary>
    private Tensor<T> ExtractFirstImage(Tensor<T> batch)
    {
        if (batch.Shape.Length != 4)
        {
            throw new ArgumentException("Batch tensor must have 4 dimensions.", nameof(batch));
        }

        int dim0 = batch.Shape[0];
        int dim1 = batch.Shape[1];
        int dim2 = batch.Shape[2];
        int dim3 = batch.Shape[3];

        if (dim0 < 1)
        {
            throw new ArgumentException("Batch dimension N must be at least 1.", nameof(batch));
        }

        var firstSlice = _engine.TensorSlice(batch, new[] { 0, 0, 0, 0 }, new[] { 1, dim1, dim2, dim3 });
        var first3D = _engine.Reshape(firstSlice, new[] { dim1, dim2, dim3 });
        return NormalizeFormat(first3D);
    }

    /// <summary>
    /// Expands a single-channel image to 3 channels.
    /// </summary>
    private Tensor<T> ExpandSingleChannel(Tensor<T> image)
    {
        return _engine.Concat(new[] { image, image, image }, axis: 0);
    }

    /// <summary>
    /// Takes only the first N channels from an image.
    /// </summary>
    private Tensor<T> TakeFirstChannels(Tensor<T> image, int numChannels)
    {
        return _engine.TensorSlice(
            image,
            new[] { 0, 0, 0 },
            new[] { numChannels, image.Shape[1], image.Shape[2] });
    }

    /// <summary>
    /// Resizes an image using bilinear interpolation.
    /// </summary>
    private Tensor<T> Resize(Tensor<T> image, int targetHeight, int targetWidth)
    {
        int srcHeight = image.Shape[1];
        int srcWidth = image.Shape[2];

        double scaleH = (double)srcHeight / targetHeight;
        double scaleW = (double)srcWidth / targetWidth;

        var y0Indices = new int[targetHeight];
        var y1Indices = new int[targetHeight];
        var fracYDoubles = new double[targetHeight];
        var oneMinusFracYDoubles = new double[targetHeight];
        for (int h = 0; h < targetHeight; h++)
        {
            double y = (h + 0.5) * scaleH - 0.5;
            int y0 = Math.Max(0, Math.Min((int)Math.Floor(y), srcHeight - 1));
            int y1 = Math.Max(0, Math.Min(y0 + 1, srcHeight - 1));
            double fy = y - y0;
            y0Indices[h] = y0;
            y1Indices[h] = y1;
            fracYDoubles[h] = fy;
            oneMinusFracYDoubles[h] = 1.0 - fy;
        }

        var x0Indices = new int[targetWidth];
        var x1Indices = new int[targetWidth];
        var fracXDoubles = new double[targetWidth];
        var oneMinusFracXDoubles = new double[targetWidth];
        for (int w = 0; w < targetWidth; w++)
        {
            double x = (w + 0.5) * scaleW - 0.5;
            int x0 = Math.Max(0, Math.Min((int)Math.Floor(x), srcWidth - 1));
            int x1 = Math.Max(0, Math.Min(x0 + 1, srcWidth - 1));
            double fx = x - x0;
            x0Indices[w] = x0;
            x1Indices[w] = x1;
            fracXDoubles[w] = fx;
            oneMinusFracXDoubles[w] = 1.0 - fx;
        }

        var y0Tensor = new Tensor<int>(y0Indices, new[] { targetHeight });
        var y1Tensor = new Tensor<int>(y1Indices, new[] { targetHeight });
        var x0Tensor = new Tensor<int>(x0Indices, new[] { targetWidth });
        var x1Tensor = new Tensor<int>(x1Indices, new[] { targetWidth });

        var rowY0 = _engine.TensorGather(image, y0Tensor, axis: 1);
        var rowY1 = _engine.TensorGather(image, y1Tensor, axis: 1);

        var v00 = _engine.TensorGather(rowY0, x0Tensor, axis: 2);
        var v01 = _engine.TensorGather(rowY0, x1Tensor, axis: 2);
        var v10 = _engine.TensorGather(rowY1, x0Tensor, axis: 2);
        var v11 = _engine.TensorGather(rowY1, x1Tensor, axis: 2);

        var fracXArr = new T[targetWidth];
        var oneMinusFracXArr = new T[targetWidth];
        ConversionsHelper.FromDoubles<T>(fracXDoubles, fracXArr);
        ConversionsHelper.FromDoubles<T>(oneMinusFracXDoubles, oneMinusFracXArr);

        var fracYArr = new T[targetHeight];
        var oneMinusFracYArr = new T[targetHeight];
        ConversionsHelper.FromDoubles<T>(fracYDoubles, fracYArr);
        ConversionsHelper.FromDoubles<T>(oneMinusFracYDoubles, oneMinusFracYArr);

        var fxWeight = _engine.TensorBroadcastTo(new Tensor<T>(fracXArr, new[] { 1, 1, targetWidth }), v00._shape);
        var oneMinusFxWeight = _engine.TensorBroadcastTo(new Tensor<T>(oneMinusFracXArr, new[] { 1, 1, targetWidth }), v00._shape);
        var fyWeight = _engine.TensorBroadcastTo(new Tensor<T>(fracYArr, new[] { 1, targetHeight, 1 }), v00._shape);
        var oneMinusFyWeight = _engine.TensorBroadcastTo(new Tensor<T>(oneMinusFracYArr, new[] { 1, targetHeight, 1 }), v00._shape);

        var top = _engine.TensorAdd(
            _engine.TensorMultiply(v00, oneMinusFxWeight),
            _engine.TensorMultiply(v01, fxWeight));
        var bottom = _engine.TensorAdd(
            _engine.TensorMultiply(v10, oneMinusFxWeight),
            _engine.TensorMultiply(v11, fxWeight));

        return _engine.TensorAdd(
            _engine.TensorMultiply(top, oneMinusFyWeight),
            _engine.TensorMultiply(bottom, fyWeight));
    }

    /// <summary>
    /// Normalizes pixel values using ImageNet statistics.
    /// </summary>
    private Tensor<T> NormalizePixels(Tensor<T> image)
    {
        int channels = image.Shape[0];
        if (channels != _mean.Length || channels != _std.Length)
        {
            throw new ArgumentException(
                $"Expected {_mean.Length} channels for normalization, got {channels}.",
                nameof(image));
        }

        // Detect if values are 0-255 or 0-1
        T maxVal = FindMax(image);
        bool needsScaling = _numOps.ToDouble(maxVal) > 1.0;

        Tensor<T> scaled = needsScaling
            ? _engine.TensorDivideScalar(image, _numOps.FromDouble(255.0))
            : image;

        var meanTensor = _engine.TensorBroadcastTo(new Tensor<T>(_mean, new[] { channels, 1, 1 }), scaled._shape);
        var stdTensor = _engine.TensorBroadcastTo(new Tensor<T>(_std, new[] { channels, 1, 1 }), scaled._shape);
        return _engine.TensorDivide(_engine.TensorSubtract(scaled, meanTensor), stdTensor);
    }

    /// <summary>
    /// Finds the maximum value in a tensor.
    /// </summary>
    private T FindMax(Tensor<T> tensor)
    {
        return _engine.TensorMaxValue(tensor);
    }
}
