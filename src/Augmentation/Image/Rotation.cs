
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace AiDotNet.Augmentation.Image;

/// <summary>
/// Rotates an image by a random angle within a specified range.
/// </summary>
/// <remarks>
/// <para>
/// Rotation randomly rotates the image around its center point by an angle sampled
/// from the specified range. This simulates viewing objects from slightly different
/// angles, which helps the model become robust to orientation variations.
/// </para>
/// <para><b>For Beginners:</b> Imagine tilting your camera slightly when taking a photo.
/// The same object photographed at a slight angle is still the same object. This augmentation
/// teaches your model to recognize objects even when they're not perfectly aligned.
/// </para>
/// <para><b>When to use:</b>
/// <list type="bullet">
/// <item>Object classification where objects might appear at different angles</item>
/// <item>Document analysis (scanned documents may be slightly tilted)</item>
/// <item>Medical imaging where acquisition angle varies</item>
/// <item>Satellite imagery where orientation is arbitrary</item>
/// </list>
/// </para>
/// <para><b>When NOT to use:</b>
/// <list type="bullet">
/// <item>Facial recognition (faces should be upright)</item>
/// <item>Handwriting recognition (letters need consistent orientation)</item>
/// <item>Tasks where specific orientation is part of the classification</item>
/// </list>
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class Rotation<T> : SpatialAugmentationBase<T, ImageTensor<T>>
{
    /// <summary>
    /// Gets the minimum rotation angle in degrees (can be negative for counter-clockwise).
    /// </summary>
    public double MinAngle { get; }

    /// <summary>
    /// Gets the maximum rotation angle in degrees.
    /// </summary>
    public double MaxAngle { get; }

    /// <summary>
    /// Gets the border fill mode when pixels fall outside the original image bounds.
    /// </summary>
    public BorderMode BorderMode { get; }

    /// <summary>
    /// Gets the constant value used when BorderMode is Constant.
    /// </summary>
    public T BorderValue { get; }

    /// <summary>
    /// Gets the interpolation mode for pixel sampling.
    /// </summary>
    public InterpolationMode Interpolation { get; }

    /// <summary>
    /// Creates a new rotation augmentation.
    /// </summary>
    /// <param name="minAngle">
    /// The minimum rotation angle in degrees. Use negative values for counter-clockwise rotation.
    /// Industry standard default is -15 degrees.
    /// </param>
    /// <param name="maxAngle">
    /// The maximum rotation angle in degrees.
    /// Industry standard default is 15 degrees.
    /// </param>
    /// <param name="probability">
    /// The probability of applying this augmentation (0.0 to 1.0).
    /// Industry standard default is 0.5.
    /// </param>
    /// <param name="borderMode">
    /// How to fill pixels that fall outside the original image bounds.
    /// Industry standard default is Reflect (mirror pixels at the edge).
    /// </param>
    /// <param name="borderValue">
    /// The constant value to use when borderMode is Constant.
    /// </param>
    /// <param name="interpolation">
    /// The interpolation mode for sampling pixels.
    /// Industry standard default is Bilinear for smooth results.
    /// </param>
    /// <remarks>
    /// <para><b>For Beginners:</b> The angle range controls how much rotation is applied.
    /// A range of -15 to +15 degrees creates subtle rotations that look natural.
    /// Larger ranges (like -45 to +45) create more dramatic rotations.
    /// </para>
    /// </remarks>
    public Rotation(
        double minAngle = -15.0,
        double maxAngle = 15.0,
        double probability = 0.5,
        BorderMode borderMode = BorderMode.Reflect,
        T? borderValue = default,
        InterpolationMode interpolation = InterpolationMode.Bilinear)
        : base(probability)
    {
        if (minAngle > maxAngle)
        {
            throw new ArgumentException("minAngle must be less than or equal to maxAngle", nameof(minAngle));
        }

        MinAngle = minAngle;
        MaxAngle = maxAngle;
        BorderMode = borderMode;
        BorderValue = borderValue ?? NumOps.Zero;
        Interpolation = interpolation;
    }

    /// <summary>
    /// Applies the rotation transformation and returns transform parameters.
    /// </summary>
    protected override (ImageTensor<T> data, IDictionary<string, object> parameters) ApplyWithTransformParams(
        ImageTensor<T> data,
        AugmentationContext<T> context)
    {
        // Sample a random angle
        double angleDegrees = context.GetRandomDouble(MinAngle, MaxAngle);
        double angleRadians = angleDegrees * Math.PI / 180.0;

        var result = data.CreateEmptyLike();
        int height = data.Height;
        int width = data.Width;
        int channels = data.Channels;

        // Center of rotation in continuous coordinates (pixel i covers [i, i + 1)), the same frame the
        // bounding boxes and keypoints are rotated in
        double centerX = width / 2.0;
        double centerY = height / 2.0;

        // Precompute rotation matrix components
        double cos = SnapUnit(Math.Cos(angleRadians));
        double sin = SnapUnit(Math.Sin(angleRadians));

        var src = data.Data.Contiguous().AsSpan();
        var dst = result.Data.AsWritableSpan();
        bool channelsLast = data.ChannelOrder == ChannelOrder.HWC || data.ChannelOrder == ChannelOrder.BHWC;
        int planeStride = height * width;
        int rowStride = width * channels;
        bool isNearest = Interpolation == InterpolationMode.Nearest;

        // For each pixel in the output, find the corresponding input pixel once and sample all channels
        for (int y = 0; y < height; y++)
        {
            double dy = y + 0.5 - centerY;
            double rowSrcXBase = sin * dy + centerX - 0.5;
            double rowSrcYBase = cos * dy + centerY - 0.5;

            for (int x = 0; x < width; x++)
            {
                double dx = x + 0.5 - centerX;
                double srcX = cos * dx + rowSrcXBase;
                double srcY = -sin * dx + rowSrcYBase;

                if (srcX < 0 || srcX >= width || srcY < 0 || srcY >= height)
                {
                    if (BorderMode == BorderMode.Constant)
                    {
                        if (!channelsLast)
                        {
                            int pixOff = y * width + x;
                            for (int c = 0; c < channels; c++)
                                dst[c * planeStride + pixOff] = BorderValue;
                        }
                        else
                        {
                            int pixOff = y * rowStride + x * channels;
                            for (int c = 0; c < channels; c++)
                                dst[pixOff + c] = BorderValue;
                        }
                        continue;
                    }

                    switch (BorderMode)
                    {
                        case BorderMode.Reflect:
                            srcX = ReflectCoordinate(srcX, width);
                            srcY = ReflectCoordinate(srcY, height);
                            break;
                        case BorderMode.Wrap:
                            srcX = WrapCoordinate(srcX, width);
                            srcY = WrapCoordinate(srcY, height);
                            break;
                        case BorderMode.Clamp:
                        default:
                            srcX = Math.Max(0, Math.Min(width - 1, srcX));
                            srcY = Math.Max(0, Math.Min(height - 1, srcY));
                            break;
                    }
                }

                if (isNearest)
                {
                    int ix = Math.Max(0, Math.Min(width - 1, (int)Math.Round(srcX)));
                    int iy = Math.Max(0, Math.Min(height - 1, (int)Math.Round(srcY)));
                    if (!channelsLast)
                    {
                        int srcPix = iy * width + ix;
                        int dstPix = y * width + x;
                        for (int c = 0; c < channels; c++)
                        {
                            int cOff = c * planeStride;
                            dst[cOff + dstPix] = src[cOff + srcPix];
                        }
                    }
                    else
                    {
                        int srcPix = iy * rowStride + ix * channels;
                        int dstPix = y * rowStride + x * channels;
                        for (int c = 0; c < channels; c++)
                            dst[dstPix + c] = src[srcPix + c];
                    }
                }
                else
                {
                    double fxFloor = Math.Floor(srcX);
                    double fyFloor = Math.Floor(srcY);
                    int x0 = (int)fxFloor;
                    int x1 = x0 + 1;
                    int y0 = (int)fyFloor;
                    int y1 = y0 + 1;

                    x0 = Math.Max(0, Math.Min(width - 1, x0));
                    x1 = Math.Max(0, Math.Min(width - 1, x1));
                    y0 = Math.Max(0, Math.Min(height - 1, y0));
                    y1 = Math.Max(0, Math.Min(height - 1, y1));

                    double xFrac = srcX - fxFloor;
                    double yFrac = srcY - fyFloor;
                    double oneMinusX = 1.0 - xFrac;
                    double oneMinusY = 1.0 - yFrac;

                    if (typeof(T) == typeof(float))
                    {
                        ref float s = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src));
                        ref float d = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst));
                        if (!channelsLast)
                        {
                            int p00 = y0 * width + x0;
                            int p01 = y0 * width + x1;
                            int p10 = y1 * width + x0;
                            int p11 = y1 * width + x1;
                            int dstPix = y * width + x;
                            for (int c = 0; c < channels; c++)
                            {
                                int cOff = c * planeStride;
                                double v0 = Unsafe.Add(ref s, cOff + p00) * oneMinusX + Unsafe.Add(ref s, cOff + p01) * xFrac;
                                double v1 = Unsafe.Add(ref s, cOff + p10) * oneMinusX + Unsafe.Add(ref s, cOff + p11) * xFrac;
                                Unsafe.Add(ref d, cOff + dstPix) = (float)(v0 * oneMinusY + v1 * yFrac);
                            }
                        }
                        else
                        {
                            int p00 = y0 * rowStride + x0 * channels;
                            int p01 = y0 * rowStride + x1 * channels;
                            int p10 = y1 * rowStride + x0 * channels;
                            int p11 = y1 * rowStride + x1 * channels;
                            int dstPix = y * rowStride + x * channels;
                            for (int c = 0; c < channels; c++)
                            {
                                double v0 = Unsafe.Add(ref s, p00 + c) * oneMinusX + Unsafe.Add(ref s, p01 + c) * xFrac;
                                double v1 = Unsafe.Add(ref s, p10 + c) * oneMinusX + Unsafe.Add(ref s, p11 + c) * xFrac;
                                Unsafe.Add(ref d, dstPix + c) = (float)(v0 * oneMinusY + v1 * yFrac);
                            }
                        }
                    }
                    else if (typeof(T) == typeof(double))
                    {
                        ref double s = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src));
                        ref double d = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst));
                        if (!channelsLast)
                        {
                            int p00 = y0 * width + x0;
                            int p01 = y0 * width + x1;
                            int p10 = y1 * width + x0;
                            int p11 = y1 * width + x1;
                            int dstPix = y * width + x;
                            for (int c = 0; c < channels; c++)
                            {
                                int cOff = c * planeStride;
                                double v0 = Unsafe.Add(ref s, cOff + p00) * oneMinusX + Unsafe.Add(ref s, cOff + p01) * xFrac;
                                double v1 = Unsafe.Add(ref s, cOff + p10) * oneMinusX + Unsafe.Add(ref s, cOff + p11) * xFrac;
                                Unsafe.Add(ref d, cOff + dstPix) = v0 * oneMinusY + v1 * yFrac;
                            }
                        }
                        else
                        {
                            int p00 = y0 * rowStride + x0 * channels;
                            int p01 = y0 * rowStride + x1 * channels;
                            int p10 = y1 * rowStride + x0 * channels;
                            int p11 = y1 * rowStride + x1 * channels;
                            int dstPix = y * rowStride + x * channels;
                            for (int c = 0; c < channels; c++)
                            {
                                double v0 = Unsafe.Add(ref s, p00 + c) * oneMinusX + Unsafe.Add(ref s, p01 + c) * xFrac;
                                double v1 = Unsafe.Add(ref s, p10 + c) * oneMinusX + Unsafe.Add(ref s, p11 + c) * xFrac;
                                Unsafe.Add(ref d, dstPix + c) = v0 * oneMinusY + v1 * yFrac;
                            }
                        }
                    }
                    else
                    {
                        for (int c = 0; c < channels; c++)
                        {
                            result.SetPixel(y, x, c, BilinearInterpolate(data, srcX, srcY, c));
                        }
                    }
                }
            }
        }

        var parameters = new Dictionary<string, object>
        {
            ["angle_degrees"] = angleDegrees,
            ["angle_radians"] = angleRadians,
            ["center_x"] = centerX,
            ["center_y"] = centerY,
            ["image_width"] = width,
            ["image_height"] = height
        };

        return (result, parameters);
    }

    /// <summary>
    /// Rounds a sine or cosine within 1e-12 of 0 or +-1 to that value, so multiples of 90 degrees map pixel
    /// centers onto pixel centers exactly (Math.Cos(Math.PI / 2) is 6e-17, not 0).
    /// </summary>
    private static double SnapUnit(double value)
    {
        const double tolerance = 1e-12;
        if (Math.Abs(value) < tolerance)
            return 0.0;
        if (Math.Abs(Math.Abs(value) - 1.0) < tolerance)
            return Math.Sign(value);
        return value;
    }

    /// <summary>
    /// Samples a pixel value at non-integer coordinates using the configured interpolation.
    /// </summary>
    private T SamplePixel(ImageTensor<T> image, double x, double y, int channel)
    {
        int width = image.Width;
        int height = image.Height;

        // Handle out-of-bounds coordinates based on border mode
        if (x < 0 || x >= width || y < 0 || y >= height)
        {
            switch (BorderMode)
            {
                case BorderMode.Constant:
                    return BorderValue;

                case BorderMode.Reflect:
                    x = ReflectCoordinate(x, width);
                    y = ReflectCoordinate(y, height);
                    break;

                case BorderMode.Wrap:
                    x = WrapCoordinate(x, width);
                    y = WrapCoordinate(y, height);
                    break;

                case BorderMode.Clamp:
                default:
                    x = Math.Max(0, Math.Min(width - 1, x));
                    y = Math.Max(0, Math.Min(height - 1, y));
                    break;
            }
        }

        // Apply interpolation
        return Interpolation switch
        {
            InterpolationMode.Nearest => NearestNeighbor(image, x, y, channel),
            InterpolationMode.Bilinear => BilinearInterpolate(image, x, y, channel),
            _ => BilinearInterpolate(image, x, y, channel)
        };
    }

    private static double ReflectCoordinate(double coord, int size)
    {
        if (size <= 1)
        {
            return 0;
        }

        // Use modular arithmetic for deterministic reflection
        // Period is 2 * (size - 1) for reflection pattern
        // Use long arithmetic to prevent overflow for large sizes
        long period = 2L * (size - 1);

        // Handle negative coordinates
        coord = Math.Abs(coord);

        // Reduce to single period
        double reduced = coord % period;

        // If in second half of period, reflect back
        if (reduced >= size)
        {
            reduced = period - reduced;
        }

        return Math.Max(0, Math.Min(size - 1, reduced));
    }

    private static double WrapCoordinate(double coord, int size)
    {
        coord = coord % size;
        if (coord < 0) coord += size;
        return coord;
    }

    private static T NearestNeighbor(ImageTensor<T> image, double x, double y, int channel)
    {
        int ix = (int)Math.Round(x);
        int iy = (int)Math.Round(y);
        ix = Math.Max(0, Math.Min(image.Width - 1, ix));
        iy = Math.Max(0, Math.Min(image.Height - 1, iy));
        return image.GetPixel(iy, ix, channel);
    }

    private static T BilinearInterpolate(ImageTensor<T> image, double x, double y, int channel)
    {
        int x0 = (int)Math.Floor(x);
        int x1 = x0 + 1;
        int y0 = (int)Math.Floor(y);
        int y1 = y0 + 1;

        // Clamp to valid range
        x0 = Math.Max(0, Math.Min(image.Width - 1, x0));
        x1 = Math.Max(0, Math.Min(image.Width - 1, x1));
        y0 = Math.Max(0, Math.Min(image.Height - 1, y0));
        y1 = Math.Max(0, Math.Min(image.Height - 1, y1));

        double xFrac = x - Math.Floor(x);
        double yFrac = y - Math.Floor(y);

        // Get the four surrounding pixels
        double v00 = NumOps.ToDouble(image.GetPixel(y0, x0, channel));
        double v01 = NumOps.ToDouble(image.GetPixel(y0, x1, channel));
        double v10 = NumOps.ToDouble(image.GetPixel(y1, x0, channel));
        double v11 = NumOps.ToDouble(image.GetPixel(y1, x1, channel));

        // Bilinear interpolation
        double v0 = v00 * (1 - xFrac) + v01 * xFrac;
        double v1 = v10 * (1 - xFrac) + v11 * xFrac;
        double result = v0 * (1 - yFrac) + v1 * yFrac;

        return NumOps.FromDouble(result);
    }

    /// <summary>
    /// Transforms a bounding box after rotation.
    /// </summary>
    protected override BoundingBox<T> TransformBoundingBox(
        BoundingBox<T> box,
        IDictionary<string, object> transformParams,
        AugmentationContext<T> context)
    {
        double angleRadians = (double)transformParams["angle_radians"];
        double centerX = (double)transformParams["center_x"];
        double centerY = (double)transformParams["center_y"];

        // Get box coordinates in XYWH format
        var (x, y, w, h) = box.ToXYWH();

        // Get the four corners of the box
        double[][] corners = [
            [x, y],
            [x + w, y],
            [x + w, y + h],
            [x, y + h]
        ];

        // Rotate all corners
        double cos = Math.Cos(angleRadians);
        double sin = Math.Sin(angleRadians);

        double minX = double.MaxValue, minY = double.MaxValue;
        double maxX = double.MinValue, maxY = double.MinValue;

        foreach (var corner in corners)
        {
            double dx = corner[0] - centerX;
            double dy = corner[1] - centerY;
            double newX = cos * dx - sin * dy + centerX;
            double newY = sin * dx + cos * dy + centerY;

            minX = Math.Min(minX, newX);
            minY = Math.Min(minY, newY);
            maxX = Math.Max(maxX, newX);
            maxY = Math.Max(maxY, newY);
        }

        var result = box.Clone();
        result.X1 = NumOps.FromDouble(minX);
        result.Y1 = NumOps.FromDouble(minY);
        result.X2 = NumOps.FromDouble(maxX);
        result.Y2 = NumOps.FromDouble(maxY);
        result.Format = BoundingBoxFormat.XYXY;
        return result;
    }

    /// <summary>
    /// Transforms a keypoint after rotation.
    /// </summary>
    protected override Keypoint<T> TransformKeypoint(
        Keypoint<T> keypoint,
        IDictionary<string, object> transformParams,
        AugmentationContext<T> context)
    {
        double angleRadians = (double)transformParams["angle_radians"];
        double centerX = (double)transformParams["center_x"];
        double centerY = (double)transformParams["center_y"];

        double x = NumOps.ToDouble(keypoint.X);
        double y = NumOps.ToDouble(keypoint.Y);

        // Rotate around center
        double dx = x - centerX;
        double dy = y - centerY;
        double cos = Math.Cos(angleRadians);
        double sin = Math.Sin(angleRadians);

        double newX = cos * dx - sin * dy + centerX;
        double newY = sin * dx + cos * dy + centerY;

        var result = keypoint.Clone();
        result.X = NumOps.FromDouble(newX);
        result.Y = NumOps.FromDouble(newY);
        return result;
    }

    /// <summary>
    /// Transforms a segmentation mask after rotation.
    /// </summary>
    /// <remarks>
    /// Uses the same rotation center as the image transformation, scaled to mask dimensions
    /// if they differ from image dimensions, to ensure proper alignment.
    /// </remarks>
    protected override SegmentationMask<T> TransformMask(
        SegmentationMask<T> mask,
        IDictionary<string, object> transformParams,
        AugmentationContext<T> context)
    {
        double angleRadians = (double)transformParams["angle_radians"];
        int imageWidth = (int)transformParams["image_width"];
        int imageHeight = (int)transformParams["image_height"];
        double imageCenterX = (double)transformParams["center_x"];
        double imageCenterY = (double)transformParams["center_y"];

        var result = mask.Clone();
        int maskHeight = mask.Height;
        int maskWidth = mask.Width;

        // Scale the center to mask dimensions if they differ from image dimensions
        // This ensures the rotation pivot point is consistent between image and mask
        double centerX = imageCenterX * maskWidth / imageWidth;
        double centerY = imageCenterY * maskHeight / imageHeight;

        double cos = SnapUnit(Math.Cos(angleRadians));
        double sin = SnapUnit(Math.Sin(angleRadians));

        // Get the dense mask data
        var data = mask.ToDense();
        var rotated = new T[maskHeight, maskWidth];

        // Rotate the mask using nearest neighbor (to preserve class labels)
        for (int y = 0; y < maskHeight; y++)
        {
            for (int x = 0; x < maskWidth; x++)
            {
                // Pixel centers, as in the image loop
                double dx = x + 0.5 - centerX;
                double dy = y + 0.5 - centerY;

                // Inverse rotation to find source pixel
                double srcX = cos * dx + sin * dy + centerX - 0.5;
                double srcY = -sin * dx + cos * dy + centerY - 0.5;

                int srcXi = (int)Math.Round(srcX);
                int srcYi = (int)Math.Round(srcY);

                if (srcXi >= 0 && srcXi < maskWidth && srcYi >= 0 && srcYi < maskHeight)
                {
                    rotated[y, x] = data[srcYi, srcXi];
                }
                // else: default value (0) for out of bounds
            }
        }

        result.MaskData = rotated;
        result.Encoding = MaskEncoding.Dense;
        return result;
    }

    /// <inheritdoc />
    public override IDictionary<string, object> GetParameters()
    {
        var parameters = base.GetParameters();
        parameters["min_angle"] = MinAngle;
        parameters["max_angle"] = MaxAngle;
        parameters["border_mode"] = BorderMode.ToString();
        parameters["interpolation"] = Interpolation.ToString();
        return parameters;
    }
}

/// <summary>
/// Specifies how to handle pixels that fall outside the image bounds during transformation.
/// </summary>
public enum BorderMode
{
    /// <summary>
    /// Fill with a constant value.
    /// </summary>
    Constant,

    /// <summary>
    /// Reflect pixels at the edge (mirror).
    /// </summary>
    Reflect,

    /// <summary>
    /// Wrap around to the opposite edge.
    /// </summary>
    Wrap,

    /// <summary>
    /// Clamp to the nearest edge pixel.
    /// </summary>
    Clamp
}
