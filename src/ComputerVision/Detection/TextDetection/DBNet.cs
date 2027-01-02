using System.IO;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Detection.TextDetection;

/// <summary>
/// DBNet (Differentiable Binarization Network) text detector.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> DBNet is a state-of-the-art text detector that uses
/// differentiable binarization to segment text regions. Unlike traditional methods
/// that use a fixed threshold, DBNet learns an adaptive threshold for each pixel,
/// making it more robust to varying text appearances.</para>
///
/// <para>Key features:
/// - Differentiable binarization for end-to-end training
/// - Adaptive thresholding per pixel
/// - Fast inference with single-pass architecture
/// - Works well for both regular and irregular text shapes
/// </para>
///
/// <para>Architecture, as in the paper and its reference implementation: a ResNet backbone; a feature
/// pyramid whose four levels are reduced to a common width by 1x1 lateral convolutions, merged top-down,
/// smoothed by 3x3 convolutions to a quarter of that width and upsampled to 1/4 resolution and
/// concatenated; then two identical heads - convolution, batch norm, ReLU, then two stride-2 transposed
/// convolutions back to full resolution - predicting the probability map and the threshold map.</para>
///
/// <para>Reference: Liao et al., "Real-time Scene Text Detection with Differentiable
/// Binarization", AAAI 2020</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Real-time Scene Text Detection with Differentiable Binarization",
    "https://arxiv.org/abs/1911.08947",
    Year = 2020,
    Authors = "Minghui Liao, Zhaoyi Wan, Cong Yao, Kai Chen, Xiang Bai")]
public partial class DBNet<T> : TextDetectorBase<T>
{
    private readonly DbFeaturePyramid<T> _pyramid;
    private readonly DbHead<T> _probabilityHead;
    private readonly DbHead<T> _thresholdHead;
    private readonly int _hiddenDim;
    // Saved under the constructor parameter's name: a reopened result rebuilds the model from its constructor's arguments.
    [Newtonsoft.Json.JsonProperty("k")]
    private readonly double _k;

    /// <inheritdoc/>
    public override string Name => $"DBNet-{Options.Size}";

    /// <summary>
    /// Creates a new DBNet text detector.
    /// </summary>
    /// <param name="options">Text detection options.</param>
    /// <param name="k">Amplification factor for differentiable binarization (default 50).</param>
    public DBNet(TextDetectionOptions<T> options, double k = 50.0) : base(options)
    {
        _hiddenDim = GetHiddenDim(options.Size);
        _k = k;

        // ResNet backbone: DB-ResNet-50 by default, DB-ResNet-18 (also in the paper) when the options say so.
        Backbone = new ResNet<T>(options: new ResNetBackboneOptions { Variant = ResNetBackboneSelection.Resolve(options.Backbone) });

        // Feature pyramid (the paper's FPN, mmocr FPNC): the fused map has _hiddenDim channels at 1/4
        // resolution - 256 at the default size, as in the paper.
        _pyramid = new DbFeaturePyramid<T>(Backbone.OutputChannels, _hiddenDim);

        // Probability and threshold heads, each back to full input resolution.
        _probabilityHead = new DbHead<T>(_hiddenDim);
        _thresholdHead = new DbHead<T>(_hiddenDim);
    }

    /// <inheritdoc />
    /// <remarks>Also switches the heads' batch-norm layers.</remarks>
    public override void SetTrainingMode(bool training)
    {
        base.SetTrainingMode(training);
        _probabilityHead.SetTrainingMode(training);
        _thresholdHead.SetTrainingMode(training);
    }

    private static int GetHiddenDim(ModelSize size) => size switch
    {
        ModelSize.Nano => 64,
        ModelSize.Small => 128,
        ModelSize.Medium => 256,
        ModelSize.Large => 384,
        ModelSize.XLarge => 512,
        _ => 256
    };

    /// <inheritdoc/>
    protected override List<Tensor<T>> Forward(Tensor<T> input)
    {
        var fused = _pyramid.Forward(EnsureBackbone.ExtractFeatures(input));

        var probMap = _probabilityHead.Forward(fused);
        var threshMap = _thresholdHead.Forward(fused);

        // Apply differentiable binarization: DB = 1 / (1 + exp(-k * (P - T)))
        var binaryMap = ApplyDifferentiableBinarization(probMap, threshMap, _k);

        return new List<Tensor<T>> { probMap, threshMap, binaryMap };
    }

    /// <summary>The training shrink ratio r of the text kernel (Liao et al. 2020, Section 3.4).</summary>
    internal const double ShrinkRatio = 0.4;

    /// <summary>The threshold map's target range, [0.3, 0.7] in the reference.</summary>
    internal const double ThresholdMin = 0.3, ThresholdMax = 0.7;

    /// <summary>The paper's batch (Liao et al. 2020, Experiments, "Implementation details": "the training batch size is set to 16").</summary>
    private protected override int SampleBatchSize => 16;

    /// <summary>The paper's optimizer (Liao et al. 2020, Section 4.2): SGD with momentum 0.9 at learning rate 0.007.</summary>
    protected override AiDotNet.Interfaces.IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateTrainingOptimizer()
        => PaperSgdMomentum(0.007, 0.9);

    /// <summary>
    /// DBNet's loss (Liao et al. 2020, Section 3.4; reference DBLoss):
    /// <c>L = L_s + alpha L_b + beta L_t</c>, with alpha = 1 and beta = 10.
    /// <list type="bullet">
    /// <item><c>L_s</c>: BCE on the probability map against the shrunk text kernels, with 3:1 hard negative mining.</item>
    /// <item><c>L_b</c>: dice on the approximate binary map against the same kernels.</item>
    /// <item><c>L_t</c>: L1 on the threshold map inside each text's dilated border band.</item>
    /// </list>
    /// </summary>
    protected override Tensor<T> TextDetectionLoss(List<Tensor<T>> outputs, TextDetectionTrainingBatch targets,
        int imageWidth, int imageHeight)
    {
        var prob = outputs[0];
        var thresh = outputs[1];
        var binary = outputs[2];
        int batch = prob.Shape[0], mapHeight = prob.Shape[2], mapWidth = prob.Shape[3];
        var kernels = new List<double[][,]>();
        var masks = new List<double[][,]>();
        var borders = new List<double[][,]>();
        var borderMasks = new List<double[][,]>();
        for (int b = 0; b < batch; b++)
        {
            var (kernel, mask, border, borderMask) = BuildTargets(targets[b], imageWidth, imageHeight, mapWidth, mapHeight);
            kernels.Add(new[] { kernel });
            masks.Add(new[] { mask });
            borders.Add(new[] { border });
            borderMasks.Add(new[] { borderMask });
        }
        var kernelT = MapTensor(kernels);
        var maskT = MapTensor(masks);
        var borderT = MapTensor(borders);
        var borderMaskT = MapTensor(borderMasks);

        var bce = BinaryCrossEntropyMap(prob, kernelT);
        var probabilityLoss = WeightedMean(bce, HardNegativeWeights(bce, kernelT, maskT, 3.0));
        var thresholdLoss = WeightedMean(Engine.TensorAbs(Engine.TensorSubtract(thresh, borderT)), borderMaskT);
        var binaryLoss = DiceLoss(binary, kernelT, maskT);
        // One shape for the three terms: the reductions above return rank 0 or [1] depending on the path, and adding a
        // rank-0 term to a [1] term broadcasts forward but hands the rank-0 input a [1] gradient in backward, which
        // failed the step ("Tensor shapes must match. Got [] and [1]").
        Tensor<T> Scalar(Tensor<T> t) => Engine.Reshape(t, new[] { 1 });
        return Engine.TensorAdd(Engine.TensorAdd(Scalar(probabilityLoss), Scalar(binaryLoss)),
            Engine.TensorMultiplyScalar(Scalar(thresholdLoss), NumOps.FromDouble(10.0)));
    }

    /// <summary>
    /// The reference MakeShrinkMap and MakeBorderMap for one image. The kernel is each polygon shrunk by
    /// <c>D = A (1 - r^2) / L</c>. Polygons too small to shrink are ignored (masked out). The border target is
    /// <c>1 - distance / D</c> inside the polygon dilated by D, mapped into [0.3, 0.7].
    /// </summary>
    internal static (double[,] Kernel, double[,] Mask, double[,] Border, double[,] BorderMask) BuildTargets(
        IReadOnlyList<TextPolygonTarget> polygons, int imageWidth, int imageHeight, int mapWidth, int mapHeight)
    {
        var kernel = new double[mapHeight, mapWidth];
        var mask = new double[mapHeight, mapWidth];
        var canvas = new double[mapHeight, mapWidth];
        var borderMask = new double[mapHeight, mapWidth];
        for (int y = 0; y < mapHeight; y++) for (int x = 0; x < mapWidth; x++) mask[y, x] = 1.0;
        foreach (var target in polygons)
        {
            var polygon = ToMap(target, imageWidth, imageHeight, mapWidth, mapHeight);
            double distance = TextTargetGeometry.ShrinkDistance(polygon, ShrinkRatio);
            var shrunk = TextTargetGeometry.Area(polygon) < 1.0 || distance <= 0 ? null : TextTargetGeometry.Offset(polygon, distance);
            if (shrunk is null)
            {
                TextTargetGeometry.Fill(mask, polygon, 0.0);
                continue;
            }
            TextTargetGeometry.Fill(kernel, shrunk, 1.0);
            var dilated = TextTargetGeometry.Offset(polygon, -distance);
            if (dilated is null) continue;
            var (x0, y0, x1, y1) = TextTargetGeometry.Bounds(dilated, mapWidth, mapHeight);
            for (int y = y0; y <= y1; y++)
                for (int x = x0; x <= x1; x++)
                {
                    if (!TextTargetGeometry.Contains(dilated, x + 0.5, y + 0.5)) continue;
                    double d = TextTargetGeometry.DistanceToBoundary(polygon, x + 0.5, y + 0.5);
                    double value = 1.0 - Math.Min(1.0, d / distance);
                    if (value > canvas[y, x]) canvas[y, x] = value;
                    borderMask[y, x] = 1.0;
                }
        }
        var border = new double[mapHeight, mapWidth];
        for (int y = 0; y < mapHeight; y++)
            for (int x = 0; x < mapWidth; x++)
                border[y, x] = (canvas[y, x] * (ThresholdMax - ThresholdMin)) + ThresholdMin;
        return (kernel, mask, border, borderMask);
    }

    /// <summary>
    /// Online hard negative mining (reference BalanceCrossEntropyLoss). Every positive counts; of the
    /// negatives, only the <c>ratio * positives</c> with the largest current loss do. The weights are constants,
    /// so the selection itself carries no gradient.
    /// </summary>
    private Tensor<T> HardNegativeWeights(Tensor<T> loss, Tensor<T> kernel, Tensor<T> mask, double ratio)
    {
        return AiDotNet.Training.CompiledStepHostValue<T>.Compute(
            "DBNetHardNegativeWeights",
            new[] { loss, kernel, mask },
            loss.Shape.ToArray(),
            (inputs, outputWeights) =>
            {
                var lossVals = inputs[0].Cast<double>().ToArray();
                var kernelVals = inputs[1].Cast<double>().ToArray();
                var maskVals = inputs[2].Cast<double>().ToArray();
                var weights = new double[lossVals.Length];
                var negatives = new List<(double Loss, int Index)>();
                int positives = 0;
                for (int i = 0; i < lossVals.Length; i++)
                {
                    if (maskVals[i] < 0.5) continue;
                    if (kernelVals[i] > 0.5)
                    {
                        weights[i] = 1.0;
                        positives++;
                    }
                    else
                    {
                        negatives.Add((lossVals[i], i));
                    }
                }

                int keep = (int)Math.Min(negatives.Count, positives * ratio);
                foreach (var (_, index) in negatives.OrderByDescending(n => n.Loss).Take(keep))
                    weights[index] = 1.0;

                var typed = new Tensor<double>(outputWeights._shape, new Vector<double>(weights)).Cast<T>();
                typed.AsSpan().CopyTo(outputWeights.AsWritableSpan());
            });
    }
    /// <inheritdoc/>
    protected override List<TextRegion<T>> PostProcess(
        List<Tensor<T>> outputs,
        int imageWidth,
        int imageHeight,
        double confidenceThreshold)
    {
        var probMap = outputs[0];
        var binaryMap = outputs[2];

        int mapH = binaryMap.Shape[2];
        int mapW = binaryMap.Shape[3];
        int mapSize = mapH * mapW;
        double[] binaryData = ConversionsHelper.ToDoubles<T>((binaryMap.IsContiguous ? binaryMap : binaryMap.Contiguous()).AsSpan().Slice(0, mapSize));
        double[] probData = ConversionsHelper.ToDoubles<T>((probMap.IsContiguous ? probMap : probMap.Contiguous()).AsSpan().Slice(0, mapSize));

        double scaleX = (double)imageWidth / mapW;
        double scaleY = (double)imageHeight / mapH;

        // Binarize the probability map
        double binThreshold = NumOps.ToDouble(Options.BinaryThreshold);
        var textMask = new bool[mapH, mapW];

        for (int h = 0; h < mapH; h++)
        {
            int rowBase = h * mapW;
            for (int w = 0; w < mapW; w++)
            {
                textMask[h, w] = binaryData[rowBase + w] > binThreshold;
            }
        }

        // Find connected components
        var components = FindConnectedComponents(textMask, mapH, mapW);

        // Convert components to text regions
        var pending = new List<(List<(double X, double Y)> Polygon, double AvgProb)>();

        foreach (var component in components)
        {
            if (component.Count < 10)
                continue;

            // Compute bounding contour
            var contour = GetContour(component, textMask, mapH, mapW);

            if (contour.Count < 4)
                continue;

            // Compute average probability as confidence
            double avgProb = 0;
            foreach (var (h, w) in component)
            {
                avgProb += probData[h * mapW + w];
            }
            avgProb /= component.Count;

            if (avgProb < confidenceThreshold)
                continue;

            // The binary map marks the SHRUNK text kernel (training shrinks each polygon by
            // D = A (1 - r^2) / L, Liao et al. 2020 Eq. 7), so the detection must be dilated back out:
            // D' = A' r' / L' with r' = 1.5 (Eq. 10). Without it every box was the shrunk kernel.
            var polygon = UnclipMinAreaRectangle(contour, UnclipRatio)
                .Select(p => (X: Math.Min(Math.Max(p.X * scaleX, 0.0), imageWidth),
                              Y: Math.Min(Math.Max(p.Y * scaleY, 0.0), imageHeight)))
                .ToList();

            if (polygon.Count >= 4)
            {
                pending.Add((polygon, avgProb));
            }
        }

        var regions = new List<TextRegion<T>>(pending.Count);
        if (pending.Count > 0)
        {
            int totalValues = 0;
            for (int i = 0; i < pending.Count; i++)
                totalValues += pending[i].Polygon.Count * 2 + 1;
            var values = new double[totalValues];
            int offset = 0;
            for (int i = 0; i < pending.Count; i++)
            {
                var poly = pending[i].Polygon;
                for (int j = 0; j < poly.Count; j++)
                {
                    values[offset++] = poly[j].X;
                    values[offset++] = poly[j].Y;
                }
                values[offset++] = pending[i].AvgProb;
            }
            var converted = ConversionsHelper.FromDoubles<T>(values);
            offset = 0;
            for (int i = 0; i < pending.Count; i++)
            {
                int pCount = pending[i].Polygon.Count;
                var polyT = new List<(T X, T Y)>(pCount);
                for (int j = 0; j < pCount; j++)
                {
                    polyT.Add((converted[offset], converted[offset + 1]));
                    offset += 2;
                }
                var region = TextRegion<T>.FromPolygon(polyT, converted[offset++]);
                region.RegionType = TextRegionType.Word;
                regions.Add(region);
            }
        }

        // Apply polygon NMS (returns regions sorted by confidence descending)
        regions = ApplyPolygonNMS(regions, 0.3);

        // Limit to max detections
        if (regions.Count > Options.MaxDetections)
        {
            regions = regions.Take(Options.MaxDetections).ToList();
        }

        return regions;
    }

    internal static Tensor<T> ApplyDifferentiableBinarization(Tensor<T> prob, Tensor<T> thresh, double k)
    {
        // DB (Liao et al. 2020): B = 1 / (1 + exp(-k (P - T))). Engine ops, so the binarization step -
        // the whole point of DBNet - passes gradient to both the probability and threshold heads.
        var engine = AiDotNetEngine.Current;
        var scaled = engine.TensorMultiplyScalar(
            engine.TensorSubtract(prob, thresh), MathHelper.GetNumericOperations<T>().FromDouble(k));
        return engine.Sigmoid(scaled);
    }

    /// <inheritdoc/>
    protected override long GetHeadParameterCount()
        => _pyramid.ParameterCount + _probabilityHead.ParameterCount + _thresholdHead.ParameterCount;

    /// <inheritdoc/>
    public override async Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default)
    {
        byte[] data;
        if (pathOrUrl.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
            pathOrUrl.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
        {
            using var download = AiDotNet.Helpers.SharedHttp.WithTimeout(AiDotNet.Helpers.SharedHttp.DefaultTimeout, cancellationToken);
            data = await SharedHttp.Downloads.GetByteArrayWithCancellationAsync(pathOrUrl, download.Token).ConfigureAwait(false);
        }
        else
        {
            // Use Task.Run for net471 compatibility (ReadAllBytesAsync not available)
            data = await Task.Run(() => File.ReadAllBytes(pathOrUrl), cancellationToken).ConfigureAwait(false);
        }

        using var stream = new MemoryStream(data);
        using var reader = new BinaryReader(stream);

        // Read and verify header
        int magic = reader.ReadInt32();
        if (magic != 0x44424E54) // "DBNT" in ASCII
        {
            throw new InvalidDataException($"Invalid DBNet model file. Expected magic 0x44424E54, got 0x{magic:X8}");
        }

        int version = reader.ReadInt32();
        if (version != 2)
        {
            throw new InvalidDataException(
                $"Unsupported DBNet model version: {version}. Version 2 is the paper architecture (feature " +
                "pyramid with two upsampling heads); version 1 files hold the earlier concatenation decoder, " +
                "whose layout no longer exists and cannot be loaded into it.");
        }

        string name = reader.ReadString();
        int hiddenDim = reader.ReadInt32();
        double k = reader.ReadDouble();

        if (name != Name)
        {
            throw new InvalidOperationException(
                $"DBNet configuration mismatch. Expected name={Name}, got name={name}");
        }

        if (hiddenDim != _hiddenDim)
        {
            throw new InvalidOperationException(
                $"DBNet configuration mismatch. Expected hiddenDim={_hiddenDim}, got hiddenDim={hiddenDim}");
        }

        // Validate k parameter within tolerance for floating point comparison
        const double tolerance = 1e-12;
        if (Math.Abs(k - _k) > tolerance)
        {
            throw new InvalidOperationException(
                $"DBNet configuration mismatch. Expected k={_k}, got k={k}");
        }

        // Read component weights
        EnsureBackbone.ReadParameters(reader);
        _pyramid.ReadParameters(reader);
        _probabilityHead.ReadParameters(reader);
        _thresholdHead.ReadParameters(reader);
    }

    /// <inheritdoc/>
    public override void SaveWeights(string path)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);

        // Write header
        writer.Write(0x44424E54); // "DBNT" in ASCII
        writer.Write(2); // Version 2: feature pyramid + upsampling heads
        writer.Write(Name);
        writer.Write(_hiddenDim);
        writer.Write(_k);

        // Write component weights
        EnsureBackbone.WriteParameters(writer);
        _pyramid.WriteParameters(writer);
        _probabilityHead.WriteParameters(writer);
        _thresholdHead.WriteParameters(writer);
    }

    private List<List<(int H, int W)>> FindConnectedComponents(bool[,] mask, int height, int width)
    {
        var components = new List<List<(int H, int W)>>();
        var visited = new bool[height, width];

        for (int h = 0; h < height; h++)
        {
            for (int w = 0; w < width; w++)
            {
                if (mask[h, w] && !visited[h, w])
                {
                    var component = new List<(int H, int W)>();
                    FloodFill(mask, visited, h, w, height, width, component);
                    if (component.Count > 0)
                    {
                        components.Add(component);
                    }
                }
            }
        }

        return components;
    }

    private void FloodFill(
        bool[,] mask,
        bool[,] visited,
        int startH,
        int startW,
        int height,
        int width,
        List<(int H, int W)> component)
    {
        var stack = new Stack<(int H, int W)>();
        stack.Push((startH, startW));

        while (stack.Count > 0)
        {
            var (h, w) = stack.Pop();

            if (h < 0 || h >= height || w < 0 || w >= width)
                continue;

            if (visited[h, w] || !mask[h, w])
                continue;

            visited[h, w] = true;
            component.Add((h, w));

            stack.Push((h - 1, w));
            stack.Push((h + 1, w));
            stack.Push((h, w - 1));
            stack.Push((h, w + 1));
        }
    }

    private List<(int H, int W)> GetContour(
        List<(int H, int W)> component,
        bool[,] mask,
        int height,
        int width)
    {
        // Find boundary pixels (pixels with at least one non-text neighbor)
        var boundary = new HashSet<(int H, int W)>();

        foreach (var (h, w) in component)
        {
            bool isBoundary = false;

            // Check 4-connected neighbors
            if (h == 0 || !mask[h - 1, w]) isBoundary = true;
            if (h == height - 1 || !mask[h + 1, w]) isBoundary = true;
            if (w == 0 || !mask[h, w - 1]) isBoundary = true;
            if (w == width - 1 || !mask[h, w + 1]) isBoundary = true;

            if (isBoundary)
            {
                boundary.Add((h, w));
            }
        }

        // Order boundary points by angle from centroid
        double cx = boundary.Average(p => p.W);
        double cy = boundary.Average(p => p.H);

        return boundary
            .OrderBy(p => Math.Atan2(p.H - cy, p.W - cx))
            .ToList();
    }

    /// <summary>The paper's inference dilation ratio r' (Liao et al. 2020, Section 3.5).</summary>
    internal const double UnclipRatio = 1.5;

    /// <summary>
    /// Dilates a detected kernel back to its text region: the component's minimum-area rectangle grown by
    /// D' = A' r' / L' on every side.
    /// </summary>
    /// <remarks>
    /// This is the reference post-process (mini box, unclip, mini box again). For a rectangle the Vatti offset
    /// by D' followed by its minimum-area rectangle is exactly the rectangle with each side moved out by D',
    /// so no general polygon clipper is needed.
    /// </remarks>
    internal static List<(double X, double Y)> UnclipMinAreaRectangle(IReadOnlyList<(int H, int W)> points, double ratio)
        => TextBoxGeometry.MinAreaRectangle(points, (width, height) =>
            width + height > 0 ? width * height * ratio / (2 * (width + height)) : 0.0);

    // Andrew's monotone chain; returns the hull counter-clockwise without the closing point.
    private List<TextRegion<T>> ApplyPolygonNMS(List<TextRegion<T>> regions, double iouThreshold)
    {
        if (regions.Count == 0)
            return regions;

        int n = regions.Count;
        var confT = new T[n];
        for (int i = 0; i < n; i++) confT[i] = regions[i].Confidence;
        var negConfs = ConversionsHelper.ToDoubles<T>(confT);
        var order = new int[n];
        for (int i = 0; i < n; i++)
        {
            double conf = negConfs[i];
            negConfs[i] = double.IsNaN(conf) ? double.PositiveInfinity : -conf;
            order[i] = i;
        }
        Array.Sort(negConfs, order, 0, n);
        var sorted = new List<TextRegion<T>>(n);
        for (int i = 0; i < n; i++) sorted.Add(regions[order[i]]);
        var selected = new List<TextRegion<T>>();
        var used = new bool[sorted.Count];

        for (int i = 0; i < sorted.Count; i++)
        {
            if (used[i]) continue;

            selected.Add(sorted[i]);
            used[i] = true;

            for (int j = i + 1; j < sorted.Count; j++)
            {
                if (used[j]) continue;

                double iou = ComputeBoxIoU(sorted[i].Box, sorted[j].Box);
                if (iou > iouThreshold)
                {
                    used[j] = true;
                }
            }
        }

        return selected;
    }

    private double ComputeBoxIoU(BoundingBox<T> a, BoundingBox<T> b)
    {
        double ax1 = NumOps.ToDouble(a.X1);
        double ay1 = NumOps.ToDouble(a.Y1);
        double ax2 = NumOps.ToDouble(a.X2);
        double ay2 = NumOps.ToDouble(a.Y2);

        double bx1 = NumOps.ToDouble(b.X1);
        double by1 = NumOps.ToDouble(b.Y1);
        double bx2 = NumOps.ToDouble(b.X2);
        double by2 = NumOps.ToDouble(b.Y2);

        double intersectX1 = Math.Max(ax1, bx1);
        double intersectY1 = Math.Max(ay1, by1);
        double intersectX2 = Math.Min(ax2, bx2);
        double intersectY2 = Math.Min(ay2, by2);

        double intersectW = Math.Max(0, intersectX2 - intersectX1);
        double intersectH = Math.Max(0, intersectY2 - intersectY1);
        double intersect = intersectW * intersectH;

        double areaA = (ax2 - ax1) * (ay2 - ay1);
        double areaB = (bx2 - bx1) * (by2 - by1);
        double union = areaA + areaB - intersect;

        return union > 0 ? intersect / union : 0;
    }
}

/// <summary>
/// DBNet's feature pyramid (Liao et al. 2020; mmocr <c>FPNC</c>): 1x1 lateral convolutions to a common
/// width, a top-down merge, 3x3 smoothing to a quarter of that width per level, and all levels
/// upsampled to the finest level's resolution and concatenated.
/// </summary>
internal sealed class DbFeaturePyramid<T> : CvParameterModule<T>
{
    private readonly Conv2D<T>[] _lateral;
    private readonly Conv2D<T>[] _smooth;

    public DbFeaturePyramid(IReadOnlyList<int> stageChannels, int width)
    {
        if (width % 4 != 0)
        {
            throw new ArgumentException($"The pyramid width must be divisible by 4; got {width}.", nameof(width));
        }

        _lateral = stageChannels.Select(channels => new Conv2D<T>(channels, width, kernelSize: 1)).ToArray();
        _smooth = stageChannels.Select(_ => new Conv2D<T>(width, width / 4, kernelSize: 3, padding: 1)).ToArray();
    }

    public Tensor<T> Forward(List<Tensor<T>> features)
    {
        if (features.Count != _lateral.Length)
        {
            throw new ArgumentException(
                $"Expected {_lateral.Length} backbone stages, got {features.Count}.", nameof(features));
        }

        var engine = AiDotNetEngine.Current;
        int levels = features.Count;
        var merged = new Tensor<T>[levels];
        for (int i = levels - 1; i >= 0; i--)
        {
            var lateral = _lateral[i].Forward(features[i]);
            merged[i] = i == levels - 1
                ? lateral
                : engine.TensorAdd(lateral, CvTensorOps<T>.ResizeNearest(merged[i + 1], lateral.Shape[2], lateral.Shape[3]));
        }

        int height = merged[0].Shape[2], width = merged[0].Shape[3];
        var smoothed = new Tensor<T>[levels];
        for (int i = 0; i < levels; i++)
        {
            // Deepest level first, as the reference implementation concatenates them.
            var level = _smooth[levels - 1 - i].Forward(merged[levels - 1 - i]);
            smoothed[i] = i == levels - 1 ? level : CvTensorOps<T>.ResizeNearest(level, height, width);
        }

        return engine.TensorConcatenate(smoothed, 1);
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren() => _lateral.Concat(_smooth);

    public void WriteParameters(BinaryWriter writer)
    {
        foreach (var conv in _lateral.Concat(_smooth))
        {
            conv.WriteParameters(writer);
        }
    }

    public void ReadParameters(BinaryReader reader)
    {
        foreach (var conv in _lateral.Concat(_smooth))
        {
            conv.ReadParameters(reader);
        }
    }
}

/// <summary>
/// One DBNet prediction head (probability or threshold): 3x3 convolution to a quarter of the width,
/// batch norm and ReLU, a stride-2 transposed convolution with batch norm and ReLU, and a stride-2
/// transposed convolution to one channel, then a sigmoid - from 1/4 resolution back to full.
/// </summary>
internal sealed class DbHead<T> : CvParameterModule<T>
{
    private readonly Conv2D<T> _conv;
    private readonly BatchNorm2D<T> _norm1;
    private readonly ConvTranspose2D<T> _up1;
    private readonly BatchNorm2D<T> _norm2;
    private readonly ConvTranspose2D<T> _up2;

    public DbHead(int width)
    {
        int inner = width / 4;
        _conv = new Conv2D<T>(width, inner, kernelSize: 3, padding: 1);
        _norm1 = new BatchNorm2D<T>(inner);
        _up1 = new ConvTranspose2D<T>(inner, inner, kernelSize: 2, stride: 2);
        _norm2 = new BatchNorm2D<T>(inner);
        _up2 = new ConvTranspose2D<T>(inner, 1, kernelSize: 2, stride: 2);
    }

    public Tensor<T> Forward(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var h = engine.ReLU(_norm1.Forward(_conv.Forward(x)));
        h = engine.ReLU(_norm2.Forward(_up1.Forward(h)));
        return engine.Sigmoid(_up2.Forward(h));
    }

    public void SetTrainingMode(bool training)
    {
        _norm1.SetTrainingMode(training);
        _norm2.SetTrainingMode(training);
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
        => new IParameterSource<T>?[] { _conv, _norm1, _up1, _norm2, _up2 };

    public void WriteParameters(BinaryWriter writer)
    {
        _conv.WriteParameters(writer);
        _norm1.WriteParameters(writer);
        _up1.WriteParameters(writer);
        _norm2.WriteParameters(writer);
        _up2.WriteParameters(writer);
    }

    public void ReadParameters(BinaryReader reader)
    {
        _conv.ReadParameters(reader);
        _norm1.ReadParameters(reader);
        _up1.ReadParameters(reader);
        _norm2.ReadParameters(reader);
        _up2.ReadParameters(reader);
    }
}
