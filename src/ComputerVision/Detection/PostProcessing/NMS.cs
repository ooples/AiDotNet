using System.Buffers;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.ObjectDetection;

namespace AiDotNet.ComputerVision.Detection.PostProcessing;

/// <summary>
/// Implements Non-Maximum Suppression (NMS) algorithms for removing duplicate detections.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> When an object detector runs, it often produces multiple
/// overlapping bounding boxes for the same object. NMS removes these duplicates by:
/// 1. Keeping the detection with highest confidence
/// 2. Removing other detections that overlap too much with it
/// 3. Repeating until all duplicates are removed
/// </para>
/// </remarks>
public class NMS<T>
{
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Creates a new NMS instance.
    /// </summary>
    public NMS()
    {
        _numOps = Tensors.Helpers.MathHelper.GetNumericOperations<T>();
    }

    /// <summary>
    /// Performs standard NMS on a list of detections.
    /// </summary>
    /// <param name="detections">List of detections to filter.</param>
    /// <param name="iouThreshold">IoU threshold above which boxes are considered duplicates.</param>
    /// <returns>Filtered list of detections.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the classic NMS algorithm:
    /// 1. Sort detections by confidence (highest first)
    /// 2. Take the top detection, add to results
    /// 3. Remove all detections that overlap with it by more than iouThreshold
    /// 4. Repeat until no detections remain
    /// </para>
    /// </remarks>
    public List<Detection<T>> Apply(List<Detection<T>> detections, double iouThreshold)
    {
        int n = detections.Count;
        if (n == 0) return new List<Detection<T>>();
        if (n == 1) return new List<Detection<T>>(1) { detections[0] };

        // Pre-extract box coordinates, areas, and negated scores (for ascending Array.Sort -> descending score)
        double[] negScores = ArrayPool<double>.Shared.Rent(n);
        T[] confT = ArrayPool<T>.Shared.Rent(n);
        int[] indices = ArrayPool<int>.Shared.Rent(n);
        double[] x1 = ArrayPool<double>.Shared.Rent(n);
        double[] y1 = ArrayPool<double>.Shared.Rent(n);
        double[] x2 = ArrayPool<double>.Shared.Rent(n);
        double[] y2 = ArrayPool<double>.Shared.Rent(n);
        double[] areas = ArrayPool<double>.Shared.Rent(n);
        bool[] suppressed = ArrayPool<bool>.Shared.Rent(n);

        try
        {
            for (int i = 0; i < n; i++)
            {
                confT[i] = detections[i].Confidence;
            }
            ConversionsHelper.ToDoubles<T>(new ReadOnlySpan<T>(confT, 0, n), new Span<double>(negScores, 0, n));

            for (int i = 0; i < n; i++)
            {
                var det = detections[i];
                double conf = negScores[i];
                negScores[i] = double.IsNaN(conf) ? double.PositiveInfinity : -conf;
                indices[i] = i;
                var (bx1, by1, bx2, by2) = det.Box.ToXYXY();
                x1[i] = bx1;
                y1[i] = by1;
                x2[i] = bx2;
                y2[i] = by2;
                double bw = bx2 - bx1;
                double bh = by2 - by1;
                areas[i] = (bw > 0 && bh > 0) ? bw * bh : 0.0;
                suppressed[i] = false;
            }

            Array.Sort(negScores, indices, 0, n);

            var kept = new List<Detection<T>>();

            for (int i = 0; i < n; i++)
            {
                if (suppressed[i]) continue;

                int idxI = indices[i];
                kept.Add(detections[idxI]);

                double ix1 = x1[idxI];
                double iy1 = y1[idxI];
                double ix2 = x2[idxI];
                double iy2 = y2[idxI];
                double iArea = areas[idxI];

                // Suppress all boxes with IoU > threshold
                for (int j = i + 1; j < n; j++)
                {
                    if (suppressed[j]) continue;

                    int idxJ = indices[j];
                    double interW = Math.Min(ix2, x2[idxJ]) - Math.Max(ix1, x1[idxJ]);
                    if (interW <= 0) continue;
                    double interH = Math.Min(iy2, y2[idxJ]) - Math.Max(iy1, y1[idxJ]);
                    if (interH <= 0) continue;

                    double interArea = interW * interH;
                    double unionArea = iArea + areas[idxJ] - interArea;
                    if (unionArea > 0 && (interArea / unionArea) > iouThreshold)
                    {
                        suppressed[j] = true;
                    }
                }
            }

            return kept;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(negScores);
            ArrayPool<T>.Shared.Return(confT);
            ArrayPool<int>.Shared.Return(indices);
            ArrayPool<double>.Shared.Return(x1);
            ArrayPool<double>.Shared.Return(y1);
            ArrayPool<double>.Shared.Return(x2);
            ArrayPool<double>.Shared.Return(y2);
            ArrayPool<double>.Shared.Return(areas);
            ArrayPool<bool>.Shared.Return(suppressed);
        }
    }

    /// <summary>
    /// Performs class-aware NMS (applies NMS separately per class).
    /// </summary>
    /// <param name="detections">List of detections to filter.</param>
    /// <param name="iouThreshold">IoU threshold for suppression.</param>
    /// <returns>Filtered list of detections.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Class-aware NMS only suppresses boxes of the same class.
    /// This allows a "person" detection to overlap with a "car" detection without either
    /// being suppressed.</para>
    /// </remarks>
    public List<Detection<T>> ApplyClassAware(List<Detection<T>> detections, double iouThreshold)
    {
        int n = detections.Count;
        if (n == 0) return new List<Detection<T>>();
        if (n == 1) return new List<Detection<T>>(1) { detections[0] };

        // Single-pass sort by confidence descending, then suppress only same-class boxes
        double[] negScores = ArrayPool<double>.Shared.Rent(n);
        T[] confT = ArrayPool<T>.Shared.Rent(n);
        int[] indices = ArrayPool<int>.Shared.Rent(n);
        int[] classIds = ArrayPool<int>.Shared.Rent(n);
        double[] x1 = ArrayPool<double>.Shared.Rent(n);
        double[] y1 = ArrayPool<double>.Shared.Rent(n);
        double[] x2 = ArrayPool<double>.Shared.Rent(n);
        double[] y2 = ArrayPool<double>.Shared.Rent(n);
        double[] areas = ArrayPool<double>.Shared.Rent(n);
        bool[] suppressed = ArrayPool<bool>.Shared.Rent(n);

        try
        {
            for (int i = 0; i < n; i++)
            {
                confT[i] = detections[i].Confidence;
            }
            ConversionsHelper.ToDoubles<T>(new ReadOnlySpan<T>(confT, 0, n), new Span<double>(negScores, 0, n));

            for (int i = 0; i < n; i++)
            {
                var det = detections[i];
                double conf = negScores[i];
                negScores[i] = double.IsNaN(conf) ? double.PositiveInfinity : -conf;
                indices[i] = i;
                classIds[i] = det.ClassId;
                var (bx1, by1, bx2, by2) = det.Box.ToXYXY();
                x1[i] = bx1;
                y1[i] = by1;
                x2[i] = bx2;
                y2[i] = by2;
                double bw = bx2 - bx1;
                double bh = by2 - by1;
                areas[i] = (bw > 0 && bh > 0) ? bw * bh : 0.0;
                suppressed[i] = false;
            }

            Array.Sort(negScores, indices, 0, n);

            var kept = new List<Detection<T>>();

            for (int i = 0; i < n; i++)
            {
                if (suppressed[i]) continue;

                int idxI = indices[i];
                int clsI = classIds[idxI];
                kept.Add(detections[idxI]);

                double ix1 = x1[idxI];
                double iy1 = y1[idxI];
                double ix2 = x2[idxI];
                double iy2 = y2[idxI];
                double iArea = areas[idxI];

                for (int j = i + 1; j < n; j++)
                {
                    if (suppressed[j]) continue;

                    int idxJ = indices[j];
                    if (classIds[idxJ] != clsI) continue;

                    double interW = Math.Min(ix2, x2[idxJ]) - Math.Max(ix1, x1[idxJ]);
                    if (interW <= 0) continue;
                    double interH = Math.Min(iy2, y2[idxJ]) - Math.Max(iy1, y1[idxJ]);
                    if (interH <= 0) continue;

                    double interArea = interW * interH;
                    double unionArea = iArea + areas[idxJ] - interArea;
                    if (unionArea > 0 && (interArea / unionArea) > iouThreshold)
                    {
                        suppressed[j] = true;
                    }
                }
            }

            return kept;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(negScores);
            ArrayPool<T>.Shared.Return(confT);
            ArrayPool<int>.Shared.Return(indices);
            ArrayPool<int>.Shared.Return(classIds);
            ArrayPool<double>.Shared.Return(x1);
            ArrayPool<double>.Shared.Return(y1);
            ArrayPool<double>.Shared.Return(x2);
            ArrayPool<double>.Shared.Return(y2);
            ArrayPool<double>.Shared.Return(areas);
            ArrayPool<bool>.Shared.Return(suppressed);
        }
    }

    /// <summary>
    /// Performs batched NMS for efficient processing of multiple images.
    /// </summary>
    /// <param name="batchDetections">Detections grouped by image index.</param>
    /// <param name="iouThreshold">IoU threshold for suppression.</param>
    /// <param name="classAware">Whether to apply class-aware NMS.</param>
    /// <returns>Filtered detections for each image.</returns>
    public List<List<Detection<T>>> ApplyBatched(
        List<List<Detection<T>>> batchDetections,
        double iouThreshold,
        bool classAware = true)
    {
        var results = new List<List<Detection<T>>>();

        foreach (var imageDetections in batchDetections)
        {
            var filtered = classAware
                ? ApplyClassAware(imageDetections, iouThreshold)
                : Apply(imageDetections, iouThreshold);
            results.Add(filtered);
        }

        return results;
    }

    /// <summary>
    /// Computes Intersection over Union (IoU) between two bounding boxes.
    /// </summary>
    /// <param name="box1">First bounding box.</param>
    /// <param name="box2">Second bounding box.</param>
    /// <returns>IoU value between 0 and 1.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> IoU measures how much two boxes overlap:
    /// - IoU = 0: No overlap
    /// - IoU = 1: Boxes are identical
    /// - IoU = 0.5: About 50% overlap
    /// </para>
    /// </remarks>
    public double ComputeIoU(BoundingBox<T> box1, BoundingBox<T> box2)
    {
        // Convert both boxes to XYXY format
        var (x1Min, y1Min, x1Max, y1Max) = box1.ToXYXY();
        var (x2Min, y2Min, x2Max, y2Max) = box2.ToXYXY();

        // Get intersection coordinates
        double interX1 = Math.Max(x1Min, x2Min);
        double interY1 = Math.Max(y1Min, y2Min);
        double interX2 = Math.Min(x1Max, x2Max);
        double interY2 = Math.Min(y1Max, y2Max);

        // Compute intersection area
        double intersectionWidth = Math.Max(0, interX2 - interX1);
        double intersectionHeight = Math.Max(0, interY2 - interY1);
        double intersectionArea = intersectionWidth * intersectionHeight;

        if (intersectionArea <= 0) return 0.0;

        // Compute union area
        double area1 = box1.Area();
        double area2 = box2.Area();
        double unionArea = area1 + area2 - intersectionArea;

        if (unionArea <= 0) return 0.0;

        return intersectionArea / unionArea;
    }

    /// <summary>
    /// Computes Generalized IoU (GIoU) between two bounding boxes.
    /// </summary>
    /// <param name="box1">First bounding box.</param>
    /// <param name="box2">Second bounding box.</param>
    /// <returns>GIoU value between -1 and 1.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> GIoU is an improved version of IoU that also considers
    /// the smallest enclosing box. Unlike IoU, GIoU can be negative when boxes don't overlap
    /// but provides gradients even for non-overlapping boxes.</para>
    /// </remarks>
    public double ComputeGIoU(BoundingBox<T> box1, BoundingBox<T> box2)
    {
        var (x1Min, y1Min, x1Max, y1Max) = box1.ToXYXY();
        var (x2Min, y2Min, x2Max, y2Max) = box2.ToXYXY();

        double w1 = x1Max - x1Min;
        double h1 = y1Max - y1Min;
        double area1 = (w1 > 0 && h1 > 0) ? w1 * h1 : 0.0;

        double w2 = x2Max - x2Min;
        double h2 = y2Max - y2Min;
        double area2 = (w2 > 0 && h2 > 0) ? w2 * h2 : 0.0;

        double interW = Math.Min(x1Max, x2Max) - Math.Max(x1Min, x2Min);
        double interH = Math.Min(y1Max, y2Max) - Math.Max(y1Min, y2Min);
        double intersectionArea = (interW > 0 && interH > 0) ? interW * interH : 0.0;

        double unionArea = area1 + area2 - intersectionArea;
        double iou = (intersectionArea > 0 && unionArea > 0) ? intersectionArea / unionArea : 0.0;

        double encX1 = Math.Min(x1Min, x2Min);
        double encY1 = Math.Min(y1Min, y2Min);
        double encX2 = Math.Max(x1Max, x2Max);
        double encY2 = Math.Max(y1Max, y2Max);
        double enclosingArea = (encX2 - encX1) * (encY2 - encY1);

        if (enclosingArea <= 0) return iou;

        return iou - (enclosingArea - unionArea) / enclosingArea;
    }

    /// <summary>
    /// Computes Distance IoU (DIoU) between two bounding boxes.
    /// </summary>
    /// <param name="box1">First bounding box.</param>
    /// <param name="box2">Second bounding box.</param>
    /// <returns>DIoU value.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> DIoU adds a penalty based on the distance between
    /// box centers. This helps with faster convergence during training and better
    /// localization.</para>
    /// </remarks>
    public double ComputeDIoU(BoundingBox<T> box1, BoundingBox<T> box2)
    {
        var (x1Min, y1Min, x1Max, y1Max) = box1.ToXYXY();
        var (x2Min, y2Min, x2Max, y2Max) = box2.ToXYXY();

        double w1 = x1Max - x1Min;
        double h1 = y1Max - y1Min;
        double area1 = (w1 > 0 && h1 > 0) ? w1 * h1 : 0.0;

        double w2 = x2Max - x2Min;
        double h2 = y2Max - y2Min;
        double area2 = (w2 > 0 && h2 > 0) ? w2 * h2 : 0.0;

        double interW = Math.Min(x1Max, x2Max) - Math.Max(x1Min, x2Min);
        double interH = Math.Min(y1Max, y2Max) - Math.Max(y1Min, y2Min);
        double intersectionArea = (interW > 0 && interH > 0) ? interW * interH : 0.0;

        double unionArea = area1 + area2 - intersectionArea;
        double iou = (intersectionArea > 0 && unionArea > 0) ? intersectionArea / unionArea : 0.0;

        double dcx = ((x1Min + x1Max) - (x2Min + x2Max)) * 0.5;
        double dcy = ((y1Min + y1Max) - (y2Min + y2Max)) * 0.5;
        double centerDistSq = dcx * dcx + dcy * dcy;

        double encW = Math.Max(x1Max, x2Max) - Math.Min(x1Min, x2Min);
        double encH = Math.Max(y1Max, y2Max) - Math.Min(y1Min, y2Min);
        double diagonalSq = encW * encW + encH * encH;

        if (diagonalSq <= 0) return iou;

        return iou - centerDistSq / diagonalSq;
    }

    /// <summary>
    /// Computes Complete IoU (CIoU) between two bounding boxes.
    /// </summary>
    /// <param name="box1">First bounding box.</param>
    /// <param name="box2">Second bounding box.</param>
    /// <returns>CIoU value.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> CIoU extends DIoU by also considering aspect ratio.
    /// This provides the best localization accuracy and is used in modern YOLO versions.</para>
    /// </remarks>
    public double ComputeCIoU(BoundingBox<T> box1, BoundingBox<T> box2)
    {
        var (x1Min, y1Min, x1Max, y1Max) = box1.ToXYXY();
        var (x2Min, y2Min, x2Max, y2Max) = box2.ToXYXY();

        double w1 = x1Max - x1Min;
        double h1 = y1Max - y1Min;
        double area1 = (w1 > 0 && h1 > 0) ? w1 * h1 : 0.0;

        double w2 = x2Max - x2Min;
        double h2 = y2Max - y2Min;
        double area2 = (w2 > 0 && h2 > 0) ? w2 * h2 : 0.0;

        double interW = Math.Min(x1Max, x2Max) - Math.Max(x1Min, x2Min);
        double interH = Math.Min(y1Max, y2Max) - Math.Max(y1Min, y2Min);
        double intersectionArea = (interW > 0 && interH > 0) ? interW * interH : 0.0;

        double unionArea = area1 + area2 - intersectionArea;
        double iou = (intersectionArea > 0 && unionArea > 0) ? intersectionArea / unionArea : 0.0;

        double dcx = ((x1Min + x1Max) - (x2Min + x2Max)) * 0.5;
        double dcy = ((y1Min + y1Max) - (y2Min + y2Max)) * 0.5;
        double centerDistSq = dcx * dcx + dcy * dcy;

        double encW = Math.Max(x1Max, x2Max) - Math.Min(x1Min, x2Min);
        double encH = Math.Max(y1Max, y2Max) - Math.Min(y1Min, y2Min);
        double diagonalSq = encW * encW + encH * encH;

        double diou = diagonalSq > 0 ? iou - centerDistSq / diagonalSq : iou;

        if (h1 <= 0 || h2 <= 0) return diou;

        double angleDiff = Math.Atan(w1 / h1) - Math.Atan(w2 / h2);
        double v = (4.0 / (Math.PI * Math.PI)) * angleDiff * angleDiff;
        double alpha = v / (1.0 - iou + v + 1e-7);

        return diou - alpha * v;
    }
}

/// <summary>
/// Row-wise overlap measures between two sets of XYXY boxes <c>[N, 4]</c>, as engine ops, with exactly the
/// conventions of <see cref="NMS{T}.ComputeIoU"/>, <see cref="NMS{T}.ComputeGIoU"/>,
/// <see cref="NMS{T}.ComputeDIoU"/> and <see cref="NMS{T}.ComputeCIoU"/> on XYXY boxes.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal static class BoxOverlap<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;

    private static INumericOperations<T> NumOps => MathHelper.GetNumericOperations<T>();

    private readonly struct Corners
    {
        public Corners(Tensor<T> boxes)
        {
            int n = boxes.Shape[0];
            Tensor<T> Column(int index)
                => Engine.Reshape(Engine.TensorSlice(boxes, new[] { 0, index }, new[] { n, 1 }), new[] { n });
            X1 = Column(0); Y1 = Column(1); X2 = Column(2); Y2 = Column(3);
        }

        public Corners(Tensor<T> x1, Tensor<T> y1, Tensor<T> x2, Tensor<T> y2)
        {
            X1 = x1; Y1 = y1; X2 = x2; Y2 = y2;
        }

        public Tensor<T> X1 { get; }
        public Tensor<T> Y1 { get; }
        public Tensor<T> X2 { get; }
        public Tensor<T> Y2 { get; }
    }

    /// <summary>Rows of a flat run of <c>4N</c> coordinates (or the first four columns of <c>[..., k]</c>) as <c>[N, 4]</c>.</summary>
    public static Tensor<T> AsRows(Tensor<T> boxes)
    {
        int last = boxes.Shape[boxes.Rank - 1];
        if (boxes.Rank == 1)
            return Engine.Reshape(boxes, new[] { boxes.Length / 4, 4 });
        int rows = boxes.Length / last;
        var flat = Engine.Reshape(boxes, new[] { rows, last });
        return last == 4 ? flat : Engine.TensorSlice(flat, new[] { 0, 0 }, new[] { rows, 4 });
    }

    /// <summary>
    /// IoU per row: 0 when the intersection or the union is not positive; areas clamp negative extents to zero.
    /// </summary>
    public static Tensor<T> IoU(Tensor<T> a, Tensor<T> b)
    {
        var (ca, cb) = ScaledCorners(a, b, perAxis: true);
        return IoUParts(ca, cb).IoU;
    }

    /// <summary>GIoU per row: <c>IoU - (C - U) / C</c>, or IoU itself when the enclosing area C is not positive.</summary>
    public static Tensor<T> GIoU(Tensor<T> a, Tensor<T> b)
    {
        var (ca, cb) = ScaledCorners(a, b, perAxis: true);
        var (iou, union) = IoUParts(ca, cb);
        var enclosing = Engine.TensorMultiply(
            Engine.TensorSubtract(Engine.TensorMax(ca.X2, cb.X2), Engine.TensorMin(ca.X1, cb.X1)),
            Engine.TensorSubtract(Engine.TensorMax(ca.Y2, cb.Y2), Engine.TensorMin(ca.Y1, cb.Y1)));
        var penalty = Ratio(Engine.TensorSubtract(enclosing, union), enclosing);
        return Engine.TensorSubtract(iou, penalty);
    }

    /// <summary>DIoU per row: <c>IoU - d^2 / c^2</c> (centre distance over enclosing diagonal), or IoU when c^2 is not positive.</summary>
    public static Tensor<T> DIoU(Tensor<T> a, Tensor<T> b)
    {
        var (ca, cb) = ScaledCorners(a, b, perAxis: false);
        return DIoU(ca, cb, IoU(a, b));
    }

    /// <summary>
    /// CIoU per row: <c>DIoU - alpha v</c> with <c>v = 4 / pi^2 (atan(w1 / h1) - atan(w2 / h2))^2</c> and
    /// <c>alpha = v / (1 - IoU + v + 1e-7)</c>; DIoU itself when either height is not positive.
    /// </summary>
    public static Tensor<T> CIoU(Tensor<T> a, Tensor<T> b)
    {
        var (ca, cb) = ScaledCorners(a, b, perAxis: false);
        var iou = IoU(a, b);
        var diou = DIoU(ca, cb, iou);

        var w1 = Engine.TensorSubtract(ca.X2, ca.X1);
        var h1 = Engine.TensorSubtract(ca.Y2, ca.Y1);
        var w2 = Engine.TensorSubtract(cb.X2, cb.X1);
        var h2 = Engine.TensorSubtract(cb.Y2, cb.Y1);
        var bothPositive = Engine.TensorMultiply(Engine.TensorGreaterThan(h1, NumOps.Zero), Engine.TensorGreaterThan(h2, NumOps.Zero));
        var ones = Engine.TensorOnesLike(h1);
        var safeH1 = Engine.TensorWhere(bothPositive, h1, ones);
        var safeH2 = Engine.TensorWhere(bothPositive, h2, ones);
        var angle = Engine.TensorSubtract(Engine.TensorAtan(Engine.TensorDivide(w1, safeH1)), Engine.TensorAtan(Engine.TensorDivide(w2, safeH2)));
        var v = Engine.TensorMultiplyScalar(Engine.TensorSquare(angle), NumOps.FromDouble(4.0 / (Math.PI * Math.PI)));
        var alpha = Engine.TensorDivide(v, Engine.TensorAddScalar(
            Engine.TensorAdd(Engine.ScalarMinusTensor(NumOps.One, iou), v), NumOps.FromDouble(1e-7)));
        var ciou = Engine.TensorSubtract(diou, Engine.TensorMultiply(alpha, v));
        return Engine.TensorWhere(bothPositive, ciou, diou);
    }

    /// <summary>
    /// The corners of both box sets, each row pair moved so its smallest x and y are zero, then divided by its x and y
    /// spans (<paramref name="perAxis"/>) or by the larger of the two.
    /// </summary>
    /// <remarks>
    /// IoU and GIoU are ratios of areas, unchanged by translating a row pair and by scaling each axis; DIoU's squared
    /// distances and CIoU's aspect angles are unchanged by translation and uniform scaling only. Mapping the pair into
    /// <c>[0, 1]</c> keeps the areas and squared diagonals finite in half precision, where pixel boxes overflow 65504
    /// (a 256 x 256 box already does) and the ratios became NaN. Translating first keeps them from underflowing:
    /// divided only by its largest coordinate, the box <c>[60000, 0, 60032, 1]</c> had an area of about 8e-9, which
    /// Half stores as zero, so identical boxes scored an IoU of 0. Scaling each axis by its own span keeps a thin box
    /// such as <c>[4092, 0, 4096, 0.0625]</c> at area 1 for IoU and GIoU.
    /// </remarks>
    private static (Corners A, Corners B) ScaledCorners(Tensor<T> a, Tensor<T> b, bool perAxis)
    {
        Corners ra = new Corners(a), rb = new Corners(b);
        var originX = Engine.TensorMin(Engine.TensorMin(ra.X1, ra.X2), Engine.TensorMin(rb.X1, rb.X2));
        var originY = Engine.TensorMin(Engine.TensorMin(ra.Y1, ra.Y2), Engine.TensorMin(rb.Y1, rb.Y2));
        var spanX = Engine.TensorSubtract(Engine.TensorMax(Engine.TensorMax(ra.X1, ra.X2), Engine.TensorMax(rb.X1, rb.X2)), originX);
        var spanY = Engine.TensorSubtract(Engine.TensorMax(Engine.TensorMax(ra.Y1, ra.Y2), Engine.TensorMax(rb.Y1, rb.Y2)), originY);
        Tensor<T> scaleX, scaleY;
        if (perAxis)
        {
            scaleX = Safe(spanX);
            scaleY = Safe(spanY);
        }
        else
        {
            scaleX = Safe(Engine.TensorMax(spanX, spanY));
            scaleY = scaleX;
        }

        Tensor<T> X(Tensor<T> x) => Engine.TensorDivide(Engine.TensorSubtract(x, originX), scaleX);
        Tensor<T> Y(Tensor<T> y) => Engine.TensorDivide(Engine.TensorSubtract(y, originY), scaleY);
        return (new Corners(X(ra.X1), Y(ra.Y1), X(ra.X2), Y(ra.Y2)), new Corners(X(rb.X1), Y(rb.Y1), X(rb.X2), Y(rb.Y2)));
    }

    /// <summary>The span itself where it is positive, else one, so a zero-extent pair divides by one.</summary>
    private static Tensor<T> Safe(Tensor<T> span)
        => Engine.TensorWhere(Engine.TensorGreaterThan(span, NumOps.Zero), span, Engine.TensorOnesLike(span));

    private static Tensor<T> DIoU(Corners ca, Corners cb, Tensor<T> iou)
    {
        var two = NumOps.FromDouble(2);
        var cx1 = Engine.TensorAdd(ca.X1, Engine.TensorDivideScalar(Engine.TensorSubtract(ca.X2, ca.X1), two));
        var cy1 = Engine.TensorAdd(ca.Y1, Engine.TensorDivideScalar(Engine.TensorSubtract(ca.Y2, ca.Y1), two));
        var cx2 = Engine.TensorAdd(cb.X1, Engine.TensorDivideScalar(Engine.TensorSubtract(cb.X2, cb.X1), two));
        var cy2 = Engine.TensorAdd(cb.Y1, Engine.TensorDivideScalar(Engine.TensorSubtract(cb.Y2, cb.Y1), two));
        var centerDistSq = Engine.TensorAdd(
            Engine.TensorSquare(Engine.TensorSubtract(cx1, cx2)), Engine.TensorSquare(Engine.TensorSubtract(cy1, cy2)));
        var diagonalSq = Engine.TensorAdd(
            Engine.TensorSquare(Engine.TensorSubtract(Engine.TensorMax(ca.X2, cb.X2), Engine.TensorMin(ca.X1, cb.X1))),
            Engine.TensorSquare(Engine.TensorSubtract(Engine.TensorMax(ca.Y2, cb.Y2), Engine.TensorMin(ca.Y1, cb.Y1))));
        return Engine.TensorSubtract(iou, Ratio(centerDistSq, diagonalSq));
    }

    private static (Tensor<T> IoU, Tensor<T> Union) IoUParts(Corners a, Corners b)
    {
        var interW = Engine.TensorMax(Engine.TensorSubtract(Engine.TensorMin(a.X2, b.X2), Engine.TensorMax(a.X1, b.X1)), NumOps.Zero);
        var interH = Engine.TensorMax(Engine.TensorSubtract(Engine.TensorMin(a.Y2, b.Y2), Engine.TensorMax(a.Y1, b.Y1)), NumOps.Zero);
        var intersection = Engine.TensorMultiply(interW, interH);
        var areaA = Engine.TensorMultiply(
            Engine.TensorMax(Engine.TensorSubtract(a.X2, a.X1), NumOps.Zero), Engine.TensorMax(Engine.TensorSubtract(a.Y2, a.Y1), NumOps.Zero));
        var areaB = Engine.TensorMultiply(
            Engine.TensorMax(Engine.TensorSubtract(b.X2, b.X1), NumOps.Zero), Engine.TensorMax(Engine.TensorSubtract(b.Y2, b.Y1), NumOps.Zero));
        var union = Engine.TensorSubtract(Engine.TensorAdd(areaA, areaB), intersection);
        var overlapping = Engine.TensorGreaterThan(intersection, NumOps.Zero);
        var iou = Engine.TensorMultiply(overlapping, Ratio(intersection, union));
        return (iou, union);
    }

    /// <summary><c>numerator / denominator</c> where the denominator is positive, else zero.</summary>
    private static Tensor<T> Ratio(Tensor<T> numerator, Tensor<T> denominator)
    {
        var positive = Engine.TensorGreaterThan(denominator, NumOps.Zero);
        var safe = Engine.TensorWhere(positive, denominator, Engine.TensorOnesLike(denominator));
        return Engine.TensorMultiply(positive, Engine.TensorDivide(numerator, safe));
    }
}
