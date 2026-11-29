namespace AiDotNet.Augmentation.Image;

/// <summary>
/// Crops the image to a region that contains non-empty mask content.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class CropNonEmptyMaskIfExists<T> : SpatialImageAugmenterBase<T>
{
    public int CropHeight { get; }
    public int CropWidth { get; }
    public int MaxAttempts { get; }

    public CropNonEmptyMaskIfExists(int cropHeight = 224, int cropWidth = 224,
        int maxAttempts = 10, double probability = 1.0) : base(probability)
    {
        CropHeight = cropHeight; CropWidth = cropWidth; MaxAttempts = maxAttempts;
    }

    /// <inheritdoc />
    protected override (ImageTensor<T> data, IDictionary<string, object> parameters) ApplyWithTransformParams(
        ImageTensor<T> data, AugmentationContext<T> context)
    {
        int cropH = Math.Min(CropHeight, data.Height);
        int cropW = Math.Min(CropWidth, data.Width);

        int bestY = context.GetRandomInt(0, Math.Max(1, data.Height - cropH + 1));
        int bestX = context.GetRandomInt(0, Math.Max(1, data.Width - cropW + 1));

        // Try multiple attempts to find a crop containing non-empty content
        // Use pixel variance as a proxy for non-empty regions when no mask is available
        T bestScore = NumOps.FromDouble(-1);
        var absSum = Engine.Reshape(
            Engine.ReduceSum(Engine.TensorAbs(data.ToPlanarTensor()), [0], false), [data.Height * data.Width]);
        for (int attempt = 0; attempt < MaxAttempts; attempt++)
        {
            int candY = context.GetRandomInt(0, Math.Max(1, data.Height - cropH + 1));
            int candX = context.GetRandomInt(0, Math.Max(1, data.Width - cropW + 1));

            // Check if region has non-zero content
            T score = SampledContentScore(absSum, data.Height, data.Width, candY, candX, cropH, cropW);
            if (Exceeds(score, bestScore))
            {
                bestScore = score;
                bestY = candY;
                bestX = candX;
            }

            if (Exceeds(score, NumOps.Zero)) break;
        }

        var parms = new Dictionary<string, object>
        {
            ["crop_y"] = bestY,
            ["crop_x"] = bestX,
            ["crop_h"] = cropH,
            ["crop_w"] = cropW
        };

        return (data.Crop(bestY, bestX, cropH, cropW), parms);
    }

    /// <inheritdoc />
    protected override BoundingBox<T> TransformBoundingBox(BoundingBox<T> box,
        IDictionary<string, object> transformParams, AugmentationContext<T> context)
    {
        int cropY = (int)transformParams["crop_y"];
        int cropX = (int)transformParams["crop_x"];
        int cropH = (int)transformParams["crop_h"];
        int cropW = (int)transformParams["crop_w"];

        var (bx, by, bw, bh) = box.ToXYWH();
        double newX1 = Math.Max(0, bx - cropX);
        double newY1 = Math.Max(0, by - cropY);
        double newX2 = Math.Min(cropW, bx + bw - cropX);
        double newY2 = Math.Min(cropH, by + bh - cropY);

        if (newX2 <= newX1 || newY2 <= newY1)
        {
            var empty = box.Clone();
            empty.X1 = NumOps.FromDouble(0); empty.Y1 = NumOps.FromDouble(0);
            empty.X2 = NumOps.FromDouble(0); empty.Y2 = NumOps.FromDouble(0);
            empty.Format = BoundingBoxFormat.XYXY;
            return empty;
        }

        var result = box.Clone();
        result.X1 = NumOps.FromDouble(newX1); result.Y1 = NumOps.FromDouble(newY1);
        result.X2 = NumOps.FromDouble(newX2); result.Y2 = NumOps.FromDouble(newY2);
        result.Format = BoundingBoxFormat.XYXY;
        return result;
    }

    /// <inheritdoc />
    protected override Keypoint<T> TransformKeypoint(Keypoint<T> keypoint,
        IDictionary<string, object> transformParams, AugmentationContext<T> context)
    {
        int cropY = (int)transformParams["crop_y"];
        int cropX = (int)transformParams["crop_x"];
        int cropH = (int)transformParams["crop_h"];
        int cropW = (int)transformParams["crop_w"];

        double newX = NumOps.ToDouble(keypoint.X) - cropX;
        double newY = NumOps.ToDouble(keypoint.Y) - cropY;

        var result = keypoint.Clone();
        result.X = NumOps.FromDouble(newX);
        result.Y = NumOps.FromDouble(newY);

        if (newX < 0 || newX >= cropW || newY < 0 || newY >= cropH)
            result.Visibility = 0;

        return result;
    }

    /// <inheritdoc />
    protected override SegmentationMask<T> TransformMask(SegmentationMask<T> mask,
        IDictionary<string, object> transformParams, AugmentationContext<T> context)
    {
        int cropY = (int)transformParams["crop_y"];
        int cropX = (int)transformParams["crop_x"];
        int cropH = (int)transformParams["crop_h"];
        int cropW = (int)transformParams["crop_w"];

        var dense = mask.ToDense();
        var cropped = new T[cropH, cropW];

        for (int y = 0; y < cropH; y++)
        {
            for (int x = 0; x < cropW; x++)
            {
                int srcY = cropY + y;
                int srcX = cropX + x;
                if (srcY >= 0 && srcY < mask.Height && srcX >= 0 && srcX < mask.Width)
                    cropped[y, x] = dense[srcY, srcX];
            }
        }

        return new SegmentationMask<T>(cropped, mask.Type, mask.ClassIndex)
        {
            ClassName = mask.ClassName,
            InstanceId = mask.InstanceId
        };
    }

    /// <summary>
    /// Mean over sampled crop positions (every max(1, cropH * cropW / 100)-th pixel in row-major
    /// order, skipping positions outside the image) of the absolute values summed over channels.
    /// </summary>
    private static T SampledContentScore(Tensor<T> absSum, int height, int width,
        int candY, int candX, int cropH, int cropW)
    {
        var engine = AiDotNetEngine.Current;
        int sampleStep = Math.Max(1, cropH * cropW / 100);
        var offsets = engine.TensorArange<int>(0, cropH * cropW, sampleStep);
        var rowInCrop = engine.TensorDivideScalar(offsets, cropW);
        var sy = engine.TensorAddScalar(rowInCrop, candY);
        var sx = engine.TensorAddScalar(engine.TensorSubtract(offsets, engine.TensorMultiplyScalar(rowInCrop, cropW)), candX);
        var valid = engine.TensorMultiply(engine.TensorLessThan(sy, height), engine.TensorLessThan(sx, width));
        int count = engine.TensorSum(valid);
        if (count <= 0)
        {
            return NumOps.Zero;
        }

        var flat = engine.TensorAdd(
            engine.TensorMultiplyScalar(engine.TensorClampMax(sy, height - 1), width),
            engine.TensorClampMax(sx, width - 1));
        var values = engine.TensorTake(absSum, flat);
        T sum = engine.TensorSum(engine.TensorMultiply(values, valid.Cast<T>()));
        return NumOps.Divide(sum, NumOps.FromDouble(count));
    }

    /// <summary>
    /// Whether one attempt's score is greater than another.
    /// </summary>
    private static bool Exceeds(T score, T other)
    {
        return NumOps.GreaterThan(score, other);
    }

    /// <inheritdoc />
    public override IDictionary<string, object> GetParameters()
    {
        var p = base.GetParameters();
        p["crop_height"] = CropHeight; p["crop_width"] = CropWidth;
        p["max_attempts"] = MaxAttempts;
        return p;
    }
}
