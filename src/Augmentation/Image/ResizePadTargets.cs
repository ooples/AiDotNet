namespace AiDotNet.Augmentation.Image;

/// <summary>
/// Target geometry shared by the resize and pad transforms (Resize, LongestMaxSize, SmallestMaxSize,
/// ResizeWithAspectRatio, PadToSquare): an axis-aligned scale followed by a whole-pixel offset.
/// </summary>
/// <remarks>
/// Box and keypoint coordinates are continuous (pixel i covers [i, i + 1)), so a resize from w to w' maps
/// x to x * w' / w and a pad adds its left/top margin, the same convention Pad and RandomResizedCrop use.
/// Masks are resampled with nearest-exact (source index floor((i + 0.5) * src / dst)) so class labels are
/// kept, then placed at the pad offset with zeros around them.
/// </remarks>
internal static class ResizePadTargets<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    internal const string ScaleXKey = "scale_x";
    internal const string ScaleYKey = "scale_y";
    internal const string ResizedWidthKey = "resized_width";
    internal const string ResizedHeightKey = "resized_height";
    internal const string PadLeftKey = "pad_left";
    internal const string PadTopKey = "pad_top";
    internal const string OutputWidthKey = "output_width";
    internal const string OutputHeightKey = "output_height";

    /// <summary>
    /// Transform parameters for an image of srcWidth x srcHeight resized to resizedWidth x resizedHeight and
    /// then placed at (padLeft, padTop) in an outputWidth x outputHeight canvas.
    /// </summary>
    internal static Dictionary<string, object> Parameters(int srcWidth, int srcHeight, int resizedWidth, int resizedHeight,
        int padLeft, int padTop, int outputWidth, int outputHeight)
    {
        return new Dictionary<string, object>
        {
            [ScaleXKey] = (double)resizedWidth / srcWidth,
            [ScaleYKey] = (double)resizedHeight / srcHeight,
            [ResizedWidthKey] = resizedWidth,
            [ResizedHeightKey] = resizedHeight,
            [PadLeftKey] = padLeft,
            [PadTopKey] = padTop,
            [OutputWidthKey] = outputWidth,
            [OutputHeightKey] = outputHeight,
            ["original_width"] = srcWidth,
            ["original_height"] = srcHeight
        };
    }

    internal static BoundingBox<T> TransformBoundingBox(BoundingBox<T> box, IDictionary<string, object> parameters)
    {
        double scaleX = (double)parameters[ScaleXKey];
        double scaleY = (double)parameters[ScaleYKey];
        int padLeft = (int)parameters[PadLeftKey];
        int padTop = (int)parameters[PadTopKey];

        var (xMin, yMin, xMax, yMax) = box.ToXYXY();

        var result = box.Clone();
        result.X1 = NumOps.FromDouble(xMin * scaleX + padLeft);
        result.Y1 = NumOps.FromDouble(yMin * scaleY + padTop);
        result.X2 = NumOps.FromDouble(xMax * scaleX + padLeft);
        result.Y2 = NumOps.FromDouble(yMax * scaleY + padTop);
        result.Format = BoundingBoxFormat.XYXY;
        return result;
    }

    internal static Keypoint<T> TransformKeypoint(Keypoint<T> keypoint, IDictionary<string, object> parameters)
    {
        double scaleX = (double)parameters[ScaleXKey];
        double scaleY = (double)parameters[ScaleYKey];
        int padLeft = (int)parameters[PadLeftKey];
        int padTop = (int)parameters[PadTopKey];

        var result = keypoint.Clone();
        result.X = NumOps.FromDouble(NumOps.ToDouble(keypoint.X) * scaleX + padLeft);
        result.Y = NumOps.FromDouble(NumOps.ToDouble(keypoint.Y) * scaleY + padTop);
        return result;
    }

    internal static SegmentationMask<T> TransformMask(SegmentationMask<T> mask, IDictionary<string, object> parameters)
    {
        int resizedWidth = (int)parameters[ResizedWidthKey];
        int resizedHeight = (int)parameters[ResizedHeightKey];
        int padLeft = (int)parameters[PadLeftKey];
        int padTop = (int)parameters[PadTopKey];
        int outputWidth = (int)parameters[OutputWidthKey];
        int outputHeight = (int)parameters[OutputHeightKey];

        var dense = mask.ToDense();
        int srcHeight = mask.Height;
        int srcWidth = mask.Width;
        var output = new T[outputHeight, outputWidth];

        for (int y = 0; y < resizedHeight; y++)
        {
            int srcY = Math.Min(srcHeight - 1, (int)Math.Floor((y + 0.5) * srcHeight / resizedHeight));
            for (int x = 0; x < resizedWidth; x++)
            {
                int srcX = Math.Min(srcWidth - 1, (int)Math.Floor((x + 0.5) * srcWidth / resizedWidth));
                output[y + padTop, x + padLeft] = dense[srcY, srcX];
            }
        }

        return new SegmentationMask<T>(output, mask.Type, mask.ClassIndex)
        {
            ClassName = mask.ClassName,
            InstanceId = mask.InstanceId
        };
    }
}
