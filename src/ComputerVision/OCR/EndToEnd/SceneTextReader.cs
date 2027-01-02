using AiDotNet.Attributes;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.TextDetection;
using AiDotNet.ComputerVision.OCR.Recognition;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Tensors;

namespace AiDotNet.ComputerVision.OCR.EndToEnd;

/// <summary>
/// End-to-end scene text reader that combines detection and recognition.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> SceneTextReader is a complete OCR pipeline that first
/// detects text regions in images (using CRAFT, EAST, or DBNet), then recognizes
/// the text in each region (using CRNN or TrOCR). It's designed for reading text
/// in natural images like photos of signs, billboards, and product labels.</para>
///
/// <para>Key features:
/// - Two-stage pipeline: detection + recognition
/// - Handles arbitrary text orientations
/// - Works with curved and rotated text
/// - Configurable detection and recognition models
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Detection)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
// The ABCNet [ResearchPaper] attribution was REMOVED from this class rather than having its gap closed.
//
// This is an honest, useful thing: a detector-agnostic, recognizer-agnostic two-stage text spotter that
// composes CRAFT/EAST/DBNet with CRNN/TrOCR. What it is NOT is ABCNet. ABCNet's two contributions are a
// cubic Bezier boundary representation and the BezierAlign sampling layer, and neither can be bolted onto
// a pipeline that crops a box and hands it to a separate recognizer — the whole point of ABCNet is that
// the curve parameters couple the two branches over one shared feature map.
//
// Rebuilding this class into ABCNet would have destroyed a working generic pipeline to satisfy a
// citation. Instead ABCNet exists as its own model (see ABCNet.cs, with CubicBezierCurve and
// BezierAlign), and this class keeps its own identity with no paper claim it does not implement.
//
// (For the record, the attribution was doubly wrong before: the URL originally pointed at arXiv
// 1911.09941, "Josephson linewidth in a resistively-shunted model with non-sinusoidal current-phase
// relation" — an unrelated condensed-matter paper.)
//
// [ModelMetadataExempt] is therefore required, because AIDN001 makes [ResearchPaper] mandatory on every
// concrete model. The exemption is the honest outcome here and not a way around the rule: this class
// implements no single published method, it composes methods that each carry their own citation (CRAFT,
// EAST, DBNet, CRNN, TrOCR). Substituting a survey to satisfy the attribute would re-introduce exactly
// the defect being removed — a paper reference that does not describe what the code does. Every other
// metadata attribute stays, so the class remains fully discoverable.
[ModelMetadataExempt]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
public partial class SceneTextReader<T> : ModelBase<T, Tensor<T>, Tensor<T>>
{
    private readonly TextDetectorBase<T> _detector;
    private readonly OCRBase<T> _recognizer;
    private readonly OCROptions<T> _options;

    /// <summary>
    /// Name of this scene text reader.
    /// </summary>
    public string Name => $"SceneTextReader-{_detector.Name}-{_recognizer.Name}";

    /// <summary>
    /// Creates a new scene text reader with default models.
    /// </summary>
    public SceneTextReader(OCROptions<T> options)
    {
        _options = options;

        // Initialize detector based on options
        var detectionOptions = new TextDetectionOptions<T>
        {
            Architecture = options.DetectionModel switch
            {
                TextDetectionModel.CRAFT => TextDetectionArchitecture.CRAFT,
                TextDetectionModel.EAST => TextDetectionArchitecture.EAST,
                TextDetectionModel.DBNet => TextDetectionArchitecture.DBNet,
                _ => TextDetectionArchitecture.DBNet
            },
            ConfidenceThreshold = options.ConfidenceThreshold,
            RandomSeed = options.RandomSeed
        };

        _detector = options.DetectionModel switch
        {
            TextDetectionModel.CRAFT => new CRAFT<T>(detectionOptions),
            TextDetectionModel.EAST => new EAST<T>(detectionOptions),
            TextDetectionModel.DBNet => new DBNet<T>(detectionOptions),
            _ => new DBNet<T>(detectionOptions)
        };

        // Initialize recognizer based on options
        _recognizer = options.RecognitionModel switch
        {
            TextRecognitionModel.CRNN => new CRNN<T>(options),
            TextRecognitionModel.TrOCR => new TrOCR<T>(options),
            _ => new CRNN<T>(options)
        };
    }

    /// <summary>
    /// Reads all text in an image.
    /// </summary>
    /// <param name="image">Input image tensor [batch, channels, height, width].</param>
    /// <returns>OCR result with all recognized text.</returns>
    public OCRResult<T> ReadText(Tensor<T> image)
    {
        var startTime = DateTime.UtcNow;

        int imageWidth = image.Shape[3];
        int imageHeight = image.Shape[2];

        // Step 1: Detect text regions
        var detectionResult = _detector.Detect(image);

        // Step 2: Recognize text in each region
        var recognizedTexts = new List<RecognizedText<T>>();

        foreach (var region in detectionResult.TextRegions)
        {
            // Crop text region from image
            var crop = CropRegion(image, region);

            // Recognize text
            var (text, confidence) = _recognizer.RecognizeText(crop);

            if (!string.IsNullOrWhiteSpace(text) &&
                NumOps.ToDouble(confidence) >= NumOps.ToDouble(_options.ConfidenceThreshold))
            {
                var recognized = new RecognizedText<T>(text, confidence)
                {
                    Box = region.Box,
                    Polygon = region.Polygon
                };

                recognizedTexts.Add(recognized);
            }
        }

        // Sort text regions by reading order (top-to-bottom, left-to-right)
        if (_options.GroupTextLines)
        {
            recognizedTexts = SortByReadingOrder(recognizedTexts);
        }

        // Build full text
        string fullText = string.Join(" ", recognizedTexts.Select(r => r.Text));

        return new OCRResult<T>
        {
            TextRegions = recognizedTexts,
            FullText = fullText,
            InferenceTime = DateTime.UtcNow - startTime,
            ImageWidth = imageWidth,
            ImageHeight = imageHeight
        };
    }

    /// <summary>
    /// Reads text from a pre-detected region.
    /// </summary>
    public (string text, T confidence) ReadRegion(Tensor<T> croppedRegion)
    {
        return _recognizer.RecognizeText(croppedRegion);
    }

    private Tensor<T> CropRegion(Tensor<T> image, TextRegion<T> region)
    {
        int batch = image.Shape[0];
        int channels = image.Shape[1];
        int height = image.Shape[2];
        int width = image.Shape[3];

        // Get bounding box
        double x1 = NumOps.ToDouble(region.Box.X1);
        double y1 = NumOps.ToDouble(region.Box.Y1);
        double x2 = NumOps.ToDouble(region.Box.X2);
        double y2 = NumOps.ToDouble(region.Box.Y2);

        // Clamp to image bounds. The box end is rounded UP: a detector's box ends on the last text pixel's
        // coordinate, and truncating it dropped that column/row from the crop.
        int cropX1 = Math.Min(width - 1, Math.Max(0, (int)Math.Floor(x1)));
        int cropY1 = Math.Min(height - 1, Math.Max(0, (int)Math.Floor(y1)));
        int cropX2 = Math.Min(width, (int)Math.Ceiling(x2));
        int cropY2 = Math.Min(height, (int)Math.Ceiling(y2));

        int cropW = Math.Max(1, cropX2 - cropX1);
        int cropH = Math.Max(1, cropY2 - cropY1);

        // If polygon available and text is rotated, apply perspective correction. The warp samples the FULL
        // image in its own coordinates: a quadrilateral whose corners sit exactly on its box extent maps its
        // last output column and row onto the box edge, which an axis-aligned crop does not contain.
        if (region.Polygon.Count >= 4 && Math.Abs(region.RotationAngle) > 5)
        {
            return CorrectPerspective(image, region, Engine.TensorSlice(image,
                new[] { 0, 0, cropY1, cropX1 }, new[] { batch, channels, cropH, cropW }));
        }

        return Engine.TensorSlice(image, new[] { 0, 0, cropY1, cropX1 }, new[] { batch, channels, cropH, cropW });
    }

    /// <summary>
    /// Removes perspective distortion from a text crop by warping the four
    /// polygon corners onto a canonical axis-aligned rectangle via a planar
    /// homography (DLT, Hartley &amp; Zisserman 2003 §4.1). Output is sampled
    /// with bilinear interpolation. For quads with rotation > 45° we keep
    /// the existing 90° rotate fast-path because the bilinear sampler is
    /// dominated by the corner correspondence; for the typical 5°-45°
    /// regime this is the implementation that actually undoes the warp.
    /// </summary>
    private Tensor<T> CorrectPerspective(Tensor<T> image, TextRegion<T> region, Tensor<T> crop)
    {
        if (region.Polygon.Count < 4) return crop;

        int batch = image.Shape[0];
        int channels = image.Shape[1];
        int srcH = image.Shape[2];
        int srcW = image.Shape[3];

        // Reduce arbitrary N-gon contours (N >= 4) to 4 quad corners using the
        // OpenCV-canonical extreme-points approach: tl = argmin(x+y),
        // br = argmax(x+y), tr = argmax(x-y), bl = argmin(x-y). For N == 4
        // this is a no-op pass-through to OrderQuadCorners. For N > 4 it
        // selects a stable quad bounded by the contour's extremes instead of
        // letting OrderQuadCorners silently consume the first 4 indices.
        var quad = ReducePolygonToQuad(region.Polygon);
        var (tl, tr, br, bl) = OrderQuadCorners(quad);

        // Target rectangle dimensions: preserve aspect ratio from the quad.
        double topEdge = Math.Sqrt(SqDist(tl, tr));
        double bottomEdge = Math.Sqrt(SqDist(bl, br));
        double leftEdge = Math.Sqrt(SqDist(tl, bl));
        double rightEdge = Math.Sqrt(SqDist(tr, br));
        int dstW = Math.Max(1, (int)Math.Round(Math.Max(topEdge, bottomEdge)));
        int dstH = Math.Max(1, (int)Math.Round(Math.Max(leftEdge, rightEdge)));

        // Solve for the inverse homography H^-1 mapping destination → source.
        // Target corners in destination image space:
        var (dx, dy) = (
            new[] { 0.0, dstW - 1.0, dstW - 1.0, 0.0 },
            new[] { 0.0, 0.0, dstH - 1.0, dstH - 1.0 });
        // Source corners in full-image coordinates: the warp samples the whole image, so every point of the
        // quadrilateral (including its right and bottom edges) is inside the sampled tensor.
        var (sx, sy) = (
            new[] { tl.X, tr.X, br.X, bl.X },
            new[] { tl.Y, tr.Y, br.Y, bl.Y });
        if (!SolveHomographyDLT(dx, dy, sx, sy, out double[] h))
        {
            // Degenerate corners (collinear / coincident) — fall back to crop.
            // Preserve rotation direction: a detector reporting +90° wants a
            // clockwise correction (Rotate90), -90° wants counter-clockwise
            // (Rotate270). The previous abs-based form rotated both
            // directions clockwise, which doubled the misalignment for
            // negative-rotation regions.
            if (Math.Abs(region.RotationAngle) <= 45) return crop;
            return region.RotationAngle >= 0 ? Rotate90(crop) : Rotate270(crop);
        }

        // Warp.
        double[] srcData = ConversionsHelper.ToDoubles<T>((image.IsContiguous ? image : image.Contiguous()).AsSpan());
        double[] dstData = new double[batch * channels * dstH * dstW];
        int srcPlane = srcH * srcW;
        int dstPlane = dstH * dstW;
        for (int b = 0; b < batch; b++)
        {
            for (int c = 0; c < channels; c++)
            {
                int srcBase = (b * channels + c) * srcPlane;
                int dstBase = (b * channels + c) * dstPlane;
                for (int y = 0; y < dstH; y++)
                {
                    int dstRow = dstBase + y * dstW;
                    for (int x = 0; x < dstW; x++)
                    {
                        // (x, y) in dst → (xs, ys) in src via the projective map.
                        double w = h[6] * x + h[7] * y + 1.0;
                        if (Math.Abs(w) < 1e-12) continue;
                        double xs = (h[0] * x + h[1] * y + h[2]) / w;
                        double ys = (h[3] * x + h[4] * y + h[5]) / w;
                        if (double.IsNaN(xs) || double.IsInfinity(xs)) xs = 0.0;
                        if (double.IsNaN(ys) || double.IsInfinity(ys)) ys = 0.0;
                        xs = Math.Max(0.0, Math.Min(srcW - 1, xs));
                        ys = Math.Max(0.0, Math.Min(srcH - 1, ys));
                        int x0 = (int)Math.Floor(xs);
                        int y0 = (int)Math.Floor(ys);
                        int x1 = Math.Min(x0 + 1, srcW - 1);
                        int y1 = Math.Min(y0 + 1, srcH - 1);
                        double fx = xs - x0;
                        double fy = ys - y0;
                        double v00 = srcData[srcBase + y0 * srcW + x0];
                        double v10 = srcData[srcBase + y0 * srcW + x1];
                        double v01 = srcData[srcBase + y1 * srcW + x0];
                        double v11 = srcData[srcBase + y1 * srcW + x1];
                        dstData[dstRow + x] = (v00 * (1 - fx) + v10 * fx) * (1 - fy)
                            + (v01 * (1 - fx) + v11 * fx) * fy;
                    }
                }
            }
        }
        var output = new Tensor<T>(new[] { batch, channels, dstH, dstW });
        ConversionsHelper.FromDoubles<T>(dstData, output.AsWritableSpan());
        return output;
    }

    /// <summary>
    /// Reduces a polygon with N >= 4 vertices to a stable 4-corner quad using
    /// the canonical extreme-point selection from OpenCV's perspective-correct
    /// pipeline:
    ///   top-left     = argmin(x + y)
    ///   bottom-right = argmax(x + y)
    ///   top-right    = argmax(x - y)
    ///   bottom-left  = argmin(x - y)
    /// When N == 4 the result is the same 4 points the detector produced
    /// (ordering may differ; OrderQuadCorners re-canonicalises afterwards).
    /// When N > 4 it picks the 4 extremes instead of silently truncating to
    /// poly[0..3], which OrderQuadCorners would do.
    /// </summary>
    private static List<(T X, T Y)> ReducePolygonToQuad(List<(T X, T Y)> poly)
    {
        if (poly.Count == 4) return poly;
        int n = poly.Count;
        var coordsT = new T[n * 2];
        for (int i = 0; i < n; i++)
        {
            coordsT[i * 2] = poly[i].X;
            coordsT[i * 2 + 1] = poly[i].Y;
        }
        var coords = ConversionsHelper.ToDoubles<T>(coordsT);
        int tlIdx = 0, brIdx = 0, trIdx = 0, blIdx = 0;
        double minSum = double.PositiveInfinity, maxSum = double.NegativeInfinity;
        double maxDiff = double.NegativeInfinity, minDiff = double.PositiveInfinity;
        for (int i = 0; i < n; i++)
        {
            double x = coords[i * 2];
            double y = coords[i * 2 + 1];
            double s = x + y;
            double d = x - y;
            if (s < minSum) { minSum = s; tlIdx = i; }
            if (s > maxSum) { maxSum = s; brIdx = i; }
            if (d > maxDiff) { maxDiff = d; trIdx = i; }
            if (d < minDiff) { minDiff = d; blIdx = i; }
        }
        // Diamond / rotated-box contours have tied extrema where the same
        // vertex wins more than one of the four argmin/argmax queries —
        // returning that as a "quad" makes the homography singular and
        // CorrectPerspective silently falls back to the unrectified crop.
        // Detect duplicates and fill the missing slots with the highest-
        // perimeter vertices not already chosen, so the reduced polygon
        // stays a non-degenerate quad.
        var chosen = new int[] { tlIdx, trIdx, brIdx, blIdx };
        if (HasDistinctValues(chosen))
        {
            return new List<(T X, T Y)> { poly[tlIdx], poly[trIdx], poly[brIdx], poly[blIdx] };
        }

        // Backfill: keep distinct indices in the order encountered, then
        // pull from poly[] in order to fill any duplicated slot. This
        // guarantees 4 distinct contour vertices even on degenerate-extrema
        // shapes (a Manhattan-aligned 5-gon, an exact regular pentagon
        // centred on the origin, etc.).
        var used = new HashSet<int>();
        var quad = new List<(T X, T Y)>(4);
        foreach (int idx in chosen)
        {
            if (used.Add(idx)) quad.Add(poly[idx]);
        }
        for (int i = 0; quad.Count < 4 && i < n; i++)
        {
            if (used.Add(i)) quad.Add(poly[i]);
        }
        return quad;
    }

    private static bool HasDistinctValues(int[] indices)
    {
        for (int i = 0; i < indices.Length; i++)
            for (int j = i + 1; j < indices.Length; j++)
                if (indices[i] == indices[j]) return false;
        return true;
    }

    /// <summary>
    /// Orders 4 polygon corners as (top-left, top-right, bottom-right,
    /// bottom-left) so the homography target rectangle has a consistent
    /// orientation. Uses centroid-angle sort, which is robust to corner
    /// permutations from different detectors.
    /// </summary>
    private static ((double X, double Y) TL, (double X, double Y) TR, (double X, double Y) BR, (double X, double Y) BL)
        OrderQuadCorners(List<(T X, T Y)> poly)
    {
        // Use the base class's protected static NumOps instead of
        // Convert.ToDouble — Convert.ToDouble throws on non-IConvertible
        // generic T types and bypasses the library's numeric abstraction.
        var coordsT = new T[8];
        for (int i = 0; i < 4; i++)
        {
            coordsT[i * 2] = poly[i].X;
            coordsT[i * 2 + 1] = poly[i].Y;
        }
        var coords = ConversionsHelper.ToDoubles<T>(coordsT);
        var pts = new (double X, double Y)[4];
        for (int i = 0; i < 4; i++)
        {
            pts[i] = (coords[i * 2], coords[i * 2 + 1]);
        }
        // Centroid.
        double cx = (pts[0].X + pts[1].X + pts[2].X + pts[3].X) / 4.0;
        double cy = (pts[0].Y + pts[1].Y + pts[2].Y + pts[3].Y) / 4.0;
        // Sort by angle from centroid (ascending — Atan2 default ordering),
        // then re-anchor on the top-left corner (smallest x+y) below. The
        // re-anchoring step handles any starting position, so functional
        // correctness doesn't depend on sort direction.
        Array.Sort(pts, (a, b) => Math.Atan2(a.Y - cy, a.X - cx).CompareTo(Math.Atan2(b.Y - cy, b.X - cx)));
        int startIdx = 0;
        double minSum = double.PositiveInfinity;
        for (int i = 0; i < 4; i++)
        {
            double s = pts[i].X + pts[i].Y;
            if (s < minSum) { minSum = s; startIdx = i; }
        }
        return (
            pts[startIdx],
            pts[(startIdx + 1) % 4],
            pts[(startIdx + 2) % 4],
            pts[(startIdx + 3) % 4]);
    }

    private static double SqDist((double X, double Y) a, (double X, double Y) b)
    {
        double dx = a.X - b.X, dy = a.Y - b.Y;
        return dx * dx + dy * dy;
    }

    /// <summary>
    /// Direct Linear Transform: solves for the 8 parameters of a planar
    /// homography mapping (dx_i, dy_i) → (sx_i, sy_i) for i ∈ {0..3}.
    /// Returns false when the 8×8 normal-equation matrix is singular
    /// (collinear corners).
    /// </summary>
    private static bool SolveHomographyDLT(double[] dx, double[] dy, double[] sx, double[] sy, out double[] h)
    {
        // 8 equations, 8 unknowns. Rows alternate:
        //   x' = h0·x + h1·y + h2 − h6·x·x' − h7·y·x'
        //   y' = h3·x + h4·y + h5 − h6·x·y' − h7·y·y'
        var A = new double[8, 8];
        var b = new double[8];
        for (int i = 0; i < 4; i++)
        {
            A[2 * i, 0] = dx[i]; A[2 * i, 1] = dy[i]; A[2 * i, 2] = 1;
            A[2 * i, 6] = -dx[i] * sx[i]; A[2 * i, 7] = -dy[i] * sx[i];
            b[2 * i] = sx[i];

            A[2 * i + 1, 3] = dx[i]; A[2 * i + 1, 4] = dy[i]; A[2 * i + 1, 5] = 1;
            A[2 * i + 1, 6] = -dx[i] * sy[i]; A[2 * i + 1, 7] = -dy[i] * sy[i];
            b[2 * i + 1] = sy[i];
        }
        h = new double[8];
        return GaussianEliminate(A, b, h);
    }

    /// <summary>
    /// Gaussian elimination with partial pivoting on an 8×8 system. Returns
    /// false if the matrix is singular (a pivot ≈ 0).
    /// </summary>
    private static bool GaussianEliminate(double[,] A, double[] b, double[] x)
    {
        int n = b.Length;
        for (int i = 0; i < n; i++)
        {
            int pivot = i;
            double pivAbs = Math.Abs(A[i, i]);
            for (int r = i + 1; r < n; r++)
            {
                double a = Math.Abs(A[r, i]);
                if (a > pivAbs) { pivAbs = a; pivot = r; }
            }
            if (pivAbs < 1e-12) return false;
            if (pivot != i)
            {
                for (int c = 0; c < n; c++) (A[i, c], A[pivot, c]) = (A[pivot, c], A[i, c]);
                (b[i], b[pivot]) = (b[pivot], b[i]);
            }
            for (int r = i + 1; r < n; r++)
            {
                double m = A[r, i] / A[i, i];
                for (int c = i; c < n; c++) A[r, c] -= m * A[i, c];
                b[r] -= m * b[i];
            }
        }
        for (int i = n - 1; i >= 0; i--)
        {
            double s = b[i];
            for (int c = i + 1; c < n; c++) s -= A[i, c] * x[c];
            x[i] = s / A[i, i];
        }
        return true;
    }

    /// <summary>
    /// Bilinear-interpolated sample from a [batch, channel, H, W] tensor at
    /// a fractional position. A position outside the image is clamped to the border (OpenCV's
    /// BORDER_REPLICATE), so a corner on the image edge reads the edge pixel instead of zero.
    /// </summary>
    private T BilinearSample(Tensor<T> src, int b, int c, double xs, double ys, int srcW, int srcH)
    {
        if (double.IsNaN(xs) || double.IsNaN(ys)) return NumOps.Zero;
        xs = Math.Min(Math.Max(xs, 0.0), srcW - 1);
        ys = Math.Min(Math.Max(ys, 0.0), srcH - 1);
        int x0 = (int)Math.Floor(xs);
        int y0 = (int)Math.Floor(ys);
        int x1 = Math.Min(x0 + 1, srcW - 1);
        int y1 = Math.Min(y0 + 1, srcH - 1);
        double dxw = xs - x0, dyw = ys - y0;
        // Route every T → double via the library's NumericOperations rather
        // than Convert.ToDouble, which throws on non-IConvertible T types
        // (e.g. when a custom NumericOperations<T> is installed).
        double v00 = NumOps.ToDouble(src[b, c, y0, x0]);
        double v01 = NumOps.ToDouble(src[b, c, y0, x1]);
        double v10 = NumOps.ToDouble(src[b, c, y1, x0]);
        double v11 = NumOps.ToDouble(src[b, c, y1, x1]);
        double v = v00 * (1 - dxw) * (1 - dyw)
                 + v01 * dxw * (1 - dyw)
                 + v10 * (1 - dxw) * dyw
                 + v11 * dxw * dyw;
        return NumOps.FromDouble(v);
    }

    private Tensor<T> Rotate90(Tensor<T> input)
        // 90 degrees clockwise: output[b, c, w, height - 1 - h] = input[b, c, h, w], i.e. swap H and W, then
        // reverse the new width axis.
        => Engine.TensorFlip(Engine.TensorPermute(input, new[] { 0, 1, 3, 2 }), new[] { 3 });

    private Tensor<T> Rotate270(Tensor<T> input)
        // 90 degrees counter-clockwise (== 270 clockwise): output[b, c, width - 1 - w, h] = input[b, c, h, w],
        // i.e. swap H and W, then reverse the new height axis.
        => Engine.TensorFlip(Engine.TensorPermute(input, new[] { 0, 1, 3, 2 }), new[] { 2 });

    private List<RecognizedText<T>> SortByReadingOrder(List<RecognizedText<T>> texts)
    {
        int n = texts.Count;
        if (n <= 1)
            return texts;

        var coordsT = new T[n * 3];
        for (int i = 0; i < n; i++)
        {
            var box = texts[i].Box;
            if (box != null)
            {
                coordsT[i * 3] = box.X1;
                coordsT[i * 3 + 1] = box.Y1;
                coordsT[i * 3 + 2] = box.Y2;
            }
        }
        var coords = ConversionsHelper.ToDoubles<T>(coordsT);
        var order = new int[n];
        var y1Sort = new double[n];
        for (int i = 0; i < n; i++)
        {
            order[i] = i;
            y1Sort[i] = coords[i * 3 + 1];
        }
        Array.Sort(y1Sort, order, 0, n);

        // Group into lines based on Y-coordinate overlap
        var lineIndices = new List<List<int>>();
        var lineTops = new List<double>();
        var lineBottoms = new List<double>();

        for (int k = 0; k < n; k++)
        {
            int idx = order[k];
            double textTop = coords[idx * 3 + 1];
            double textBottom = coords[idx * 3 + 2];
            bool addedToLine = false;

            for (int l = 0; l < lineIndices.Count; l++)
            {
                double lineTop = lineTops[l];
                double lineBottom = lineBottoms[l];
                double overlapThreshold = (lineBottom - lineTop) * 0.5;

                if (textTop < lineBottom && textBottom > lineTop &&
                    Math.Min(textBottom, lineBottom) - Math.Max(textTop, lineTop) > overlapThreshold)
                {
                    lineIndices[l].Add(idx);
                    if (textTop < lineTops[l]) lineTops[l] = textTop;
                    if (textBottom > lineBottoms[l]) lineBottoms[l] = textBottom;
                    addedToLine = true;
                    break;
                }
            }

            if (!addedToLine)
            {
                lineIndices.Add(new List<int> { idx });
                lineTops.Add(textTop);
                lineBottoms.Add(textBottom);
            }
        }

        // Sort lines by top Y, and each line left-to-right
        var lineOrder = new int[lineIndices.Count];
        var lineTopArr = lineTops.ToArray();
        for (int l = 0; l < lineOrder.Length; l++) lineOrder[l] = l;
        Array.Sort(lineTopArr, lineOrder, 0, lineOrder.Length);

        var result = new List<RecognizedText<T>>(n);
        for (int lo = 0; lo < lineOrder.Length; lo++)
        {
            var idxList = lineIndices[lineOrder[lo]];
            idxList.Sort((a, b) => coords[a * 3].CompareTo(coords[b * 3]));
            for (int k = 0; k < idxList.Count; k++)
                result.Add(texts[idxList[k]]);
        }

        return result;
    }

    /// <summary>
    /// Gets the total parameter count.
    /// </summary>
    public long GetParameterCount()
    {
        return _detector.GetParameterCount() + _recognizer.GetParameterCount();
    }

    /// <summary>
    /// Loads pretrained weights.
    /// </summary>
    public async Task LoadWeightsAsync(string detectorPath, string recognizerPath, CancellationToken cancellationToken = default)
    {
        await _detector.LoadWeightsAsync(detectorPath, cancellationToken).ConfigureAwait(false);
        await _recognizer.LoadWeightsAsync(recognizerPath, cancellationToken).ConfigureAwait(false);
    }

    #region ModelBase Overrides

    /// <summary>
    /// Runs end-to-end OCR and returns region info as a tensor [numRegions, 6].
    /// Columns: confidence, textLength, x1, y1, x2, y2.
    /// </summary>
    public override Tensor<T> Predict(Tensor<T> input)
    {
        var result = ReadText(input);
        int regions = result.TextRegions.Count;
        if (regions == 0)
            return new Tensor<T>([0, 6]);

        var lengths = new double[regions];
        for (int i = 0; i < regions; i++)
            lengths[i] = result.TextRegions[i].Text.Length;
        var lengthsT = ConversionsHelper.FromDoubles<T>(lengths);

        var flat = new T[regions * 6];
        for (int i = 0; i < regions; i++)
        {
            var region = result.TextRegions[i];
            int row = i * 6;
            flat[row] = region.Confidence;
            flat[row + 1] = lengthsT[i];
            if (region.Box is not null)
            {
                flat[row + 2] = region.Box.X1;
                flat[row + 3] = region.Box.Y1;
                flat[row + 4] = region.Box.X2;
                flat[row + 5] = region.Box.Y2;
            }
        }
        var output = new Tensor<T>([regions, 6]);
        flat.AsSpan().CopyTo(output.AsWritableSpan());
        return output;
    }

    /// <summary>
    /// Not supported: the detector and the recognizer need different targets (text maps and character
    /// sequences), which a single expected-output tensor cannot carry. Train each component on its own data.
    /// </summary>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override void Train(Tensor<T> input, Tensor<T> expectedOutput)
        => throw new NotSupportedException(
            "SceneTextReader is an inference pipeline: train its text detector and recognizer separately (they need "
            + "text-map and character-sequence targets), then compose them.");

    /// <inheritdoc />
    public override ILossFunction<T> DefaultLossFunction => new MeanSquaredErrorLoss<T>();

    /// <inheritdoc />
    public override IFullModel<T, Tensor<T>, Tensor<T>> WithParameters(Vector<T> parameters)
    {
        var copy = DeepCopy();
        InterfaceGuard.Parameterizable(copy).SetParameters(parameters);
        return copy;
    }

    #endregion
}
