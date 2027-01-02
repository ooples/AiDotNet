using System.Buffers;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.ObjectDetection;

namespace AiDotNet.ComputerVision.Detection.PostProcessing;

/// <summary>
/// Implements Distance-IoU based Non-Maximum Suppression for improved localization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> DIoU-NMS is an improved version of standard NMS that considers
/// the distance between box centers, not just their overlap. This helps preserve nearby
/// objects that might be suppressed by standard NMS.</para>
/// <para>Reference: Zheng et al., "Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression", AAAI 2020</para>
/// </remarks>
public class DIoUNMS<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly NMS<T> _nms;

    /// <summary>
    /// Creates a new DIoU-NMS instance.
    /// </summary>
    public DIoUNMS()
    {
        _numOps = Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        _nms = new NMS<T>();
    }

    /// <summary>
    /// Applies DIoU-NMS to a list of detections.
    /// </summary>
    /// <param name="detections">List of detections to filter.</param>
    /// <param name="diouThreshold">DIoU threshold for suppression (typically higher than IoU threshold).</param>
    /// <returns>Filtered list of detections.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> DIoU-NMS uses the distance between box centers as an additional
    /// criterion. Two boxes might have high IoU but if their centers are far apart, they might
    /// represent different objects and should both be kept.</para>
    /// </remarks>
    public List<Detection<T>> Apply(List<Detection<T>> detections, double diouThreshold)
    {
        int n = detections.Count;
        if (n == 0) return new List<Detection<T>>();
        if (n == 1) return new List<Detection<T>>(1) { detections[0] };

        double[] negScores = ArrayPool<double>.Shared.Rent(n);
        T[] confT = ArrayPool<T>.Shared.Rent(n);
        int[] indices = ArrayPool<int>.Shared.Rent(n);
        double[] x1 = ArrayPool<double>.Shared.Rent(n);
        double[] y1 = ArrayPool<double>.Shared.Rent(n);
        double[] x2 = ArrayPool<double>.Shared.Rent(n);
        double[] y2 = ArrayPool<double>.Shared.Rent(n);
        double[] areas = ArrayPool<double>.Shared.Rent(n);
        double[] cx = ArrayPool<double>.Shared.Rent(n);
        double[] cy = ArrayPool<double>.Shared.Rent(n);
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
                cx[i] = (bx1 + bx2) * 0.5;
                cy[i] = (by1 + by2) * 0.5;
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
                double icx = cx[idxI];
                double icy = cy[idxI];

                for (int j = i + 1; j < n; j++)
                {
                    if (suppressed[j]) continue;

                    int idxJ = indices[j];
                    double jx1 = x1[idxJ];
                    double jy1 = y1[idxJ];
                    double jx2 = x2[idxJ];
                    double jy2 = y2[idxJ];

                    double interW = Math.Min(ix2, jx2) - Math.Max(ix1, jx1);
                    double interH = Math.Min(iy2, jy2) - Math.Max(iy1, jy1);
                    double interArea = (interW > 0 && interH > 0) ? interW * interH : 0.0;
                    double unionArea = iArea + areas[idxJ] - interArea;
                    double iou = (interArea > 0 && unionArea > 0) ? interArea / unionArea : 0.0;

                    double dcx = icx - cx[idxJ];
                    double dcy = icy - cy[idxJ];
                    double centerDistSq = dcx * dcx + dcy * dcy;

                    double encW = Math.Max(ix2, jx2) - Math.Min(ix1, jx1);
                    double encH = Math.Max(iy2, jy2) - Math.Min(iy1, jy1);
                    double diagonalSq = encW * encW + encH * encH;

                    double diou = diagonalSq > 0 ? iou - centerDistSq / diagonalSq : iou;
                    if (diou > diouThreshold)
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
            ArrayPool<double>.Shared.Return(cx);
            ArrayPool<double>.Shared.Return(cy);
            ArrayPool<bool>.Shared.Return(suppressed);
        }
    }

    /// <summary>
    /// Applies class-aware DIoU-NMS.
    /// </summary>
    /// <param name="detections">List of detections to filter.</param>
    /// <param name="diouThreshold">DIoU threshold for suppression.</param>
    /// <returns>Filtered list of detections with per-class DIoU-NMS applied.</returns>
    public List<Detection<T>> ApplyClassAware(List<Detection<T>> detections, double diouThreshold)
    {
        if (detections.Count == 0) return new List<Detection<T>>();

        var result = new List<Detection<T>>();

        // Group by class
        var byClass = detections.GroupBy(d => d.ClassId);

        foreach (var classGroup in byClass)
        {
            var classDetections = classGroup.ToList();
            var nmsResult = Apply(classDetections, diouThreshold);
            result.AddRange(nmsResult);
        }

        // Sort final result by confidence
        int m = result.Count;
        if (m <= 1) return result;
        var confsT = new T[m];
        for (int i = 0; i < m; i++) confsT[i] = result[i].Confidence;
        var confs = ConversionsHelper.ToDoubles<T>(confsT);
        var order = new int[m];
        for (int i = 0; i < m; i++)
        {
            double conf = confs[i];
            confs[i] = double.IsNaN(conf) ? double.PositiveInfinity : -conf;
            order[i] = i;
        }
        Array.Sort(confs, order, 0, m);
        var sorted = new List<Detection<T>>(m);
        for (int i = 0; i < m; i++) sorted.Add(result[order[i]]);
        return sorted;
    }

    /// <summary>
    /// Applies DIoU-NMS with adaptive threshold based on box density.
    /// </summary>
    /// <param name="detections">List of detections to filter.</param>
    /// <param name="baseDiouThreshold">Base DIoU threshold.</param>
    /// <param name="densityFactor">How much to adjust threshold based on density (0.0 to 1.0).</param>
    /// <returns>Filtered list of detections.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> In crowded scenes with many overlapping objects, using a fixed
    /// threshold might suppress too many valid detections. Adaptive DIoU-NMS adjusts the threshold
    /// based on the local density of detections.</para>
    /// </remarks>
    public List<Detection<T>> ApplyAdaptive(
        List<Detection<T>> detections,
        double baseDiouThreshold,
        double densityFactor = 0.5)
    {
        int n = detections.Count;
        if (n == 0) return new List<Detection<T>>();
        if (n == 1) return new List<Detection<T>>(1) { detections[0] };

        double[] negScores = ArrayPool<double>.Shared.Rent(n);
        T[] confT = ArrayPool<T>.Shared.Rent(n);
        int[] indices = ArrayPool<int>.Shared.Rent(n);
        double[] x1 = ArrayPool<double>.Shared.Rent(n);
        double[] y1 = ArrayPool<double>.Shared.Rent(n);
        double[] x2 = ArrayPool<double>.Shared.Rent(n);
        double[] y2 = ArrayPool<double>.Shared.Rent(n);
        double[] areas = ArrayPool<double>.Shared.Rent(n);
        double[] cx = ArrayPool<double>.Shared.Rent(n);
        double[] cy = ArrayPool<double>.Shared.Rent(n);
        double[] iouRow = ArrayPool<double>.Shared.Rent(n);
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
                cx[i] = (bx1 + bx2) * 0.5;
                cy[i] = (by1 + by2) * 0.5;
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
                double icx = cx[idxI];
                double icy = cy[idxI];

                // Compute IoU once per candidate and count nearby boxes
                int nearbyCount = 0;
                for (int j = i + 1; j < n; j++)
                {
                    if (suppressed[j]) continue;

                    int idxJ = indices[j];
                    double interW = Math.Min(ix2, x2[idxJ]) - Math.Max(ix1, x1[idxJ]);
                    double interH = Math.Min(iy2, y2[idxJ]) - Math.Max(iy1, y1[idxJ]);
                    double iou = 0.0;
                    if (interW > 0 && interH > 0)
                    {
                        double interArea = interW * interH;
                        double unionArea = iArea + areas[idxJ] - interArea;
                        if (unionArea > 0) iou = interArea / unionArea;
                    }
                    iouRow[j] = iou;
                    if (iou > 0.1) nearbyCount++;
                }

                // Adjust threshold based on density
                double adaptiveThreshold = baseDiouThreshold;
                if (nearbyCount > 0)
                {
                    double densityAdjustment = Math.Min(nearbyCount * 0.05 * densityFactor, 0.2);
                    adaptiveThreshold = Math.Min(baseDiouThreshold + densityAdjustment, 0.9);
                }

                // Suppress boxes above adaptive threshold reusing cached IoU
                for (int j = i + 1; j < n; j++)
                {
                    if (suppressed[j]) continue;

                    int idxJ = indices[j];
                    double dcx = icx - cx[idxJ];
                    double dcy = icy - cy[idxJ];
                    double centerDistSq = dcx * dcx + dcy * dcy;

                    double encW = Math.Max(ix2, x2[idxJ]) - Math.Min(ix1, x1[idxJ]);
                    double encH = Math.Max(iy2, y2[idxJ]) - Math.Min(iy1, y1[idxJ]);
                    double diagonalSq = encW * encW + encH * encH;

                    double iou = iouRow[j];
                    double diou = diagonalSq > 0 ? iou - centerDistSq / diagonalSq : iou;
                    if (diou > adaptiveThreshold)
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
            ArrayPool<double>.Shared.Return(cx);
            ArrayPool<double>.Shared.Return(cy);
            ArrayPool<double>.Shared.Return(iouRow);
            ArrayPool<bool>.Shared.Return(suppressed);
        }
    }

    /// <summary>
    /// Applies batched DIoU-NMS for multiple images.
    /// </summary>
    /// <param name="batchDetections">Detections for each image in the batch.</param>
    /// <param name="diouThreshold">DIoU threshold for suppression.</param>
    /// <param name="classAware">Whether to apply class-aware NMS.</param>
    /// <returns>Filtered detections for each image.</returns>
    public List<List<Detection<T>>> ApplyBatched(
        List<List<Detection<T>>> batchDetections,
        double diouThreshold,
        bool classAware = true)
    {
        var results = new List<List<Detection<T>>>();

        foreach (var imageDetections in batchDetections)
        {
            var filtered = classAware
                ? ApplyClassAware(imageDetections, diouThreshold)
                : Apply(imageDetections, diouThreshold);
            results.Add(filtered);
        }

        return results;
    }
}
