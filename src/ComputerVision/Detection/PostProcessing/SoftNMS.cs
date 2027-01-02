using System.Buffers;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.ObjectDetection;

namespace AiDotNet.ComputerVision.Detection.PostProcessing;

/// <summary>
/// Implements Soft-NMS algorithm which reduces confidence of overlapping boxes instead of removing them.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Standard NMS completely removes overlapping boxes, which can be
/// problematic when objects are close together or occluded. Soft-NMS instead reduces the
/// confidence score of overlapping boxes, allowing them to potentially survive if their
/// confidence remains above the threshold.</para>
/// <para>Reference: Bodla et al., "Soft-NMS -- Improving Object Detection With One Line of Code", ICCV 2017</para>
/// </remarks>
public class SoftNMS<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly NMS<T> _nms;

    /// <summary>
    /// Soft-NMS decay method.
    /// </summary>
    public enum DecayMethod
    {
        /// <summary>Linear decay: score = score * (1 - IoU).</summary>
        Linear,
        /// <summary>Gaussian decay: score = score * exp(-IoU^2 / sigma).</summary>
        Gaussian
    }

    /// <summary>
    /// Creates a new Soft-NMS instance.
    /// </summary>
    public SoftNMS()
    {
        _numOps = Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        _nms = new NMS<T>();
    }

    /// <summary>
    /// Applies Soft-NMS with linear decay.
    /// </summary>
    /// <param name="detections">List of detections to filter.</param>
    /// <param name="iouThreshold">IoU threshold for applying decay.</param>
    /// <param name="scoreThreshold">Minimum score to keep a detection.</param>
    /// <returns>Filtered list of detections with adjusted confidences.</returns>
    public List<Detection<T>> ApplyLinear(
        List<Detection<T>> detections,
        double iouThreshold,
        double scoreThreshold = 0.001)
    {
        return Apply(detections, iouThreshold, scoreThreshold, DecayMethod.Linear, 0.5);
    }

    /// <summary>
    /// Applies Soft-NMS with Gaussian decay.
    /// </summary>
    /// <param name="detections">List of detections to filter.</param>
    /// <param name="sigma">Gaussian decay parameter (higher = slower decay).</param>
    /// <param name="scoreThreshold">Minimum score to keep a detection.</param>
    /// <returns>Filtered list of detections with adjusted confidences.</returns>
    public List<Detection<T>> ApplyGaussian(
        List<Detection<T>> detections,
        double sigma = 0.5,
        double scoreThreshold = 0.001)
    {
        return Apply(detections, 1.0, scoreThreshold, DecayMethod.Gaussian, sigma);
    }

    /// <summary>
    /// Applies Soft-NMS with configurable decay method.
    /// </summary>
    /// <param name="detections">List of detections to filter.</param>
    /// <param name="iouThreshold">IoU threshold (for linear) or ignored (for Gaussian).</param>
    /// <param name="scoreThreshold">Minimum score to keep a detection.</param>
    /// <param name="method">Decay method to use.</param>
    /// <param name="sigma">Sigma parameter for Gaussian decay.</param>
    /// <returns>Filtered list of detections with adjusted confidences.</returns>
    public List<Detection<T>> Apply(
        List<Detection<T>> detections,
        double iouThreshold,
        double scoreThreshold,
        DecayMethod method,
        double sigma)
    {
        int n = detections.Count;
        if (n == 0) return new List<Detection<T>>();

        // Pre-extract box coordinates, areas, scores, and original indices into pooled arrays
        int[] indices = ArrayPool<int>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(n);
        T[] confT = ArrayPool<T>.Shared.Rent(n);
        double[] x1 = ArrayPool<double>.Shared.Rent(n);
        double[] y1 = ArrayPool<double>.Shared.Rent(n);
        double[] x2 = ArrayPool<double>.Shared.Rent(n);
        double[] y2 = ArrayPool<double>.Shared.Rent(n);
        double[] areas = ArrayPool<double>.Shared.Rent(n);

        try
        {
            for (int i = 0; i < n; i++)
            {
                confT[i] = detections[i].Confidence;
            }
            ConversionsHelper.ToDoubles<T>(new ReadOnlySpan<T>(confT, 0, n), new Span<double>(scores, 0, n));

            for (int i = 0; i < n; i++)
            {
                var det = detections[i];
                indices[i] = i;
                var (bx1, by1, bx2, by2) = det.Box.ToXYXY();
                x1[i] = bx1;
                y1[i] = by1;
                x2[i] = bx2;
                y2[i] = by2;
                double bw = bx2 - bx1;
                double bh = by2 - by1;
                areas[i] = (bw > 0 && bh > 0) ? bw * bh : 0.0;
            }

            var keptIdx = new List<int>();
            var keptScores = new List<double>();
            int remaining = n;
            double negInvSigma = -1.0 / sigma;
            bool isLinear = method == DecayMethod.Linear;

            while (remaining > 0)
            {
                // Find detection with max score
                int maxPos = 0;
                double maxScore = scores[0];
                for (int i = 1; i < remaining; i++)
                {
                    if (scores[i] > maxScore)
                    {
                        maxScore = scores[i];
                        maxPos = i;
                    }
                }

                int maxIdx = indices[maxPos];
                double mx1 = x1[maxPos];
                double my1 = y1[maxPos];
                double mx2 = x2[maxPos];
                double my2 = y2[maxPos];
                double mArea = areas[maxPos];

                // Remove maxPos in O(1) by swapping with last element
                int last = --remaining;
                if (maxPos != last)
                {
                    indices[maxPos] = indices[last];
                    scores[maxPos] = scores[last];
                    x1[maxPos] = x1[last];
                    y1[maxPos] = y1[last];
                    x2[maxPos] = x2[last];
                    y2[maxPos] = y2[last];
                    areas[maxPos] = areas[last];
                }

                if (maxScore >= scoreThreshold)
                {
                    keptIdx.Add(maxIdx);
                    keptScores.Add(maxScore);
                }

                // Decay remaining scores and compact out any below scoreThreshold in a single pass
                int write = 0;
                for (int i = 0; i < remaining; i++)
                {
                    double score = scores[i];
                    double interW = Math.Min(mx2, x2[i]) - Math.Max(mx1, x1[i]);
                    if (interW > 0)
                    {
                        double interH = Math.Min(my2, y2[i]) - Math.Max(my1, y1[i]);
                        if (interH > 0)
                        {
                            double interArea = interW * interH;
                            double unionArea = mArea + areas[i] - interArea;
                            if (unionArea > 0)
                            {
                                double iou = interArea / unionArea;
                                if (isLinear)
                                {
                                    if (iou > iouThreshold)
                                    {
                                        score *= (1.0 - iou);
                                    }
                                }
                                else
                                {
                                    score *= Math.Exp((iou * iou) * negInvSigma);
                                }
                            }
                        }
                    }

                    if (score >= scoreThreshold)
                    {
                        if (write != i)
                        {
                            indices[write] = indices[i];
                            x1[write] = x1[i];
                            y1[write] = y1[i];
                            x2[write] = x2[i];
                            y2[write] = y2[i];
                            areas[write] = areas[i];
                        }
                        scores[write] = score;
                        write++;
                    }
                }
                remaining = write;
            }

            int keptCount = keptIdx.Count;
            var kept = new List<Detection<T>>(keptCount);
            if (keptCount > 0)
            {
                var keptScoresT = ConversionsHelper.FromDoubles<T>(keptScores.ToArray());
                for (int i = 0; i < keptCount; i++)
                {
                    var maxDet = detections[keptIdx[i]];
                    kept.Add(new Detection<T>(
                        maxDet.Box,
                        maxDet.ClassId,
                        keptScoresT[i],
                        maxDet.ClassName)
                    {
                        Mask = maxDet.Mask,
                        Keypoints = maxDet.Keypoints,
                        TrackId = maxDet.TrackId
                    });
                }
            }

            return kept;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(indices);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<T>.Shared.Return(confT);
            ArrayPool<double>.Shared.Return(x1);
            ArrayPool<double>.Shared.Return(y1);
            ArrayPool<double>.Shared.Return(x2);
            ArrayPool<double>.Shared.Return(y2);
            ArrayPool<double>.Shared.Return(areas);
        }
    }

    /// <summary>
    /// Applies class-aware Soft-NMS.
    /// </summary>
    /// <param name="detections">List of detections to filter.</param>
    /// <param name="iouThreshold">IoU threshold for linear decay.</param>
    /// <param name="scoreThreshold">Minimum score to keep.</param>
    /// <param name="method">Decay method.</param>
    /// <param name="sigma">Sigma for Gaussian decay.</param>
    /// <returns>Filtered detections with per-class Soft-NMS applied.</returns>
    public List<Detection<T>> ApplyClassAware(
        List<Detection<T>> detections,
        double iouThreshold = 0.5,
        double scoreThreshold = 0.001,
        DecayMethod method = DecayMethod.Gaussian,
        double sigma = 0.5)
    {
        if (detections.Count == 0) return new List<Detection<T>>();

        var result = new List<Detection<T>>();

        // Group by class
        var byClass = detections.GroupBy(d => d.ClassId);

        foreach (var classGroup in byClass)
        {
            var classDetections = classGroup.ToList();
            var nmsResult = Apply(classDetections, iouThreshold, scoreThreshold, method, sigma);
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
}
