namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>Finds the prediction that stands for an example object, as the official <c>embed_image_query</c>.</summary>
internal static class OwlExample
{
    /// <summary>
    /// The token whose class embedding is the query: among the boxes that overlap the example's box nearly as well as the best
    /// one, the one least like the mean embedding, because the loss makes only one of them name the object.
    /// </summary>
    /// <param name="example">The example's box (x1, y1, x2, y2).</param>
    /// <param name="boxes">The predicted boxes (cx, cy, w, h).</param>
    /// <param name="embeddings">The class embedding of each prediction.</param>
    public static int TokenFor(double[] example, double[] boxes, double[] embeddings)
    {
        int tokens = boxes.Length / 4, width = embeddings.Length / tokens;
        var overlaps = new (double IoU, double GIoU)[tokens];
        for (int t = 0; t < tokens; t++)
        {
            double cx = boxes[t * 4], cy = boxes[t * 4 + 1], w = boxes[t * 4 + 2], h = boxes[t * 4 + 3];
            overlaps[t] = Overlap(example, new[] { cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2 });
        }
        var fit = Array.ConvertAll(overlaps, o => o.IoU);
        double least = fit.Max() * 0.8;
        if (fit.Max() <= 0)
        {
            // No box overlaps: the generalized overlap still says which are near.
            fit = Array.ConvertAll(overlaps, o => o.GIoU);
            least = Math.Min(fit.Max(), 0.0) * 1.2;
        }
        var mean = new double[width];
        for (int t = 0; t < tokens; t++)
            for (int k = 0; k < width; k++) mean[k] += embeddings[t * width + k] / tokens;
        int chosen = -1;
        double lowest = double.PositiveInfinity;
        for (int t = 0; t < tokens; t++)
        {
            if (!(fit[t] >= least)) continue;
            double similarity = 0;
            for (int k = 0; k < width; k++) similarity += mean[k] * embeddings[t * width + k];
            if (chosen < 0 || similarity < lowest) (chosen, lowest) = (t, similarity);
        }
        return chosen >= 0 ? chosen : throw new InvalidOperationException("The model predicted no usable box in the example image.");
    }

    /// <summary>The intersection over union of two boxes (x1, y1, x2, y2), and its generalized form.</summary>
    public static (double IoU, double GIoU) Overlap(double[] a, double[] b)
    {
        double shared = Math.Max(0, Math.Min(a[2], b[2]) - Math.Max(a[0], b[0])) * Math.Max(0, Math.Min(a[3], b[3]) - Math.Max(a[1], b[1]));
        double union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared;
        double hull = (Math.Max(a[2], b[2]) - Math.Min(a[0], b[0])) * (Math.Max(a[3], b[3]) - Math.Min(a[1], b[1]));
        double iou = union > 0 ? shared / union : 0;
        return (iou, hull > 0 ? iou - (hull - union) / hull : iou);
    }
}
