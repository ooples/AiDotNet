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
/// CRAFT (Character Region Awareness for Text) detector.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> CRAFT detects text by identifying individual characters
/// and the connections (affinity) between them. This approach works well for scene text
/// with arbitrary orientations and curved text.</para>
///
/// <para>Key features:
/// - Character region score map
/// - Affinity score map (character connections)
/// - Works with arbitrary shaped text
/// - Good for scene text detection
/// </para>
///
/// <para>Reference: Baek et al., "Character Region Awareness for Text Detection", CVPR 2019</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Character Region Awareness for Text Detection",
    "https://arxiv.org/abs/1904.01941",
    Year = 2019,
    Authors = "Youngmin Baek, Bado Lee, Dongyoon Han, Sangdoo Yun, Hwalsuk Lee")]
public partial class CRAFT<T> : TextDetectorBase<T>
{
    // The CRAFT U-network of clovaai/CRAFT-pytorch (craft.py): four double_conv merges, each a 1x1 convolution,
    // batch norm and ReLU, then a 3x3 convolution, batch norm and ReLU, followed by conv_cls (3x3, 3x3, 3x3, 1x1
    // with ReLUs, then a 1x1 to the two score channels). conv_cls's last 1x1 is held as two one-channel heads, the
    // region (channel 0) and affinity (channel 1) rows of the reference's two-channel kernel.
    private readonly Conv2D<T> _up1Reduce, _up2Reduce, _up3Reduce, _up4Reduce;
    private readonly BatchNorm2D<T> _up1ReduceNorm, _up2ReduceNorm, _up3ReduceNorm, _up4ReduceNorm;
    private readonly Conv2D<T> _up1Fuse, _up2Fuse, _up3Fuse, _up4Fuse;
    private readonly BatchNorm2D<T> _up1FuseNorm, _up2FuseNorm, _up3FuseNorm, _up4FuseNorm;
    private readonly Conv2D<T> _cls0, _cls2, _cls4, _cls6;
    private readonly Conv2D<T> _regionHead;
    private readonly Conv2D<T> _affinityHead;
    private readonly int _hiddenDim;

    private (Conv2D<T> Reduce, BatchNorm2D<T> ReduceNorm, Conv2D<T> Fuse, BatchNorm2D<T> FuseNorm)[] Merges => new[]
    {
        (_up1Reduce, _up1ReduceNorm, _up1Fuse, _up1FuseNorm),
        (_up2Reduce, _up2ReduceNorm, _up2Fuse, _up2FuseNorm),
        (_up3Reduce, _up3ReduceNorm, _up3Fuse, _up3FuseNorm),
        (_up4Reduce, _up4ReduceNorm, _up4Fuse, _up4FuseNorm),
    };

    private Conv2D<T>[] ClassifierConvolutions => new[] { _cls0, _cls2, _cls4, _cls6 };

    /// <inheritdoc/>
    public override string Name => $"CRAFT-{Options.Size}";

    /// <summary>
    /// Creates a new CRAFT text detector.
    /// </summary>
    /// <remarks>
    /// The decoder widths scale with <see cref="TextDetectionOptions{T}.Size"/>: with decoder width <c>h</c> the four merges
    /// have middle widths h, h/2, h/4, h/8 and outputs h/2, h/4, h/8, h/16, and conv_cls has widths h/16, h/16, h/32, h/32.
    /// <see cref="ModelSize.XLarge"/> (h = 512) is the published network exactly (double_conv(1024, 512, 256) ...
    /// double_conv(128, 64, 32), conv_cls 32, 32, 16, 16, 2).
    /// </remarks>
    public CRAFT(TextDetectionOptions<T> options) : base(options)
    {
        _hiddenDim = GetHiddenDim(options.Size);
        int h = _hiddenDim;

        // The paper's backbone is VGG-16 with batch norm (Baek et al. 2019, section 3.1), cut as CRAFT-pytorch's
        // basenet: taps conv2_2, conv3_2, conv4_2 and conv5_2 (batch-norm outputs) plus fc7.
        Backbone = new VGG16BNBackbone<T>();
        var c = Backbone.OutputChannels;

        // upconv1 reads fc7 concatenated with the conv5_2 tap (both stride 16); each later merge reads the upsampled
        // decoder map concatenated with the next finer tap.
        int[] mids = { h, h / 2, h / 4, h / 8 };
        int[] outs = { h / 2, h / 4, h / 8, h / 16 };
        int[] inputs = { c[4] + c[3], outs[0] + c[2], outs[1] + c[1], outs[2] + c[0] };
        _up1Reduce = new Conv2D<T>(inputs[0], mids[0], kernelSize: 1);
        _up1ReduceNorm = new BatchNorm2D<T>(mids[0]);
        _up1Fuse = new Conv2D<T>(mids[0], outs[0], kernelSize: 3, padding: 1);
        _up1FuseNorm = new BatchNorm2D<T>(outs[0]);
        _up2Reduce = new Conv2D<T>(inputs[1], mids[1], kernelSize: 1);
        _up2ReduceNorm = new BatchNorm2D<T>(mids[1]);
        _up2Fuse = new Conv2D<T>(mids[1], outs[1], kernelSize: 3, padding: 1);
        _up2FuseNorm = new BatchNorm2D<T>(outs[1]);
        _up3Reduce = new Conv2D<T>(inputs[2], mids[2], kernelSize: 1);
        _up3ReduceNorm = new BatchNorm2D<T>(mids[2]);
        _up3Fuse = new Conv2D<T>(mids[2], outs[2], kernelSize: 3, padding: 1);
        _up3FuseNorm = new BatchNorm2D<T>(outs[2]);
        _up4Reduce = new Conv2D<T>(inputs[3], mids[3], kernelSize: 1);
        _up4ReduceNorm = new BatchNorm2D<T>(mids[3]);
        _up4Fuse = new Conv2D<T>(mids[3], outs[3], kernelSize: 3, padding: 1);
        _up4FuseNorm = new BatchNorm2D<T>(outs[3]);

        // conv_cls: 3x3 (h/16), 3x3 (h/16), 3x3 (h/32), 1x1 (h/32), each with ReLU, then 1x1 to the two scores.
        // Floor the narrowest Nano head at 16/8 channels so four stacked ReLU convs do not collapse to dead
        // 2-channel bottlenecks; Medium/Large/XLarge keep the exact paper ratios (h/16, h/32).
        int clsWide = Math.Max(MinimumWideClassifier, h / 16);
        int clsNarrow = Math.Max(MinimumNarrowClassifier, h / 32);
        _cls0 = new Conv2D<T>(outs[3], clsWide, kernelSize: 3, padding: 1);
        _cls2 = new Conv2D<T>(clsWide, clsWide, kernelSize: 3, padding: 1);
        _cls4 = new Conv2D<T>(clsWide, clsNarrow, kernelSize: 3, padding: 1);
        _cls6 = new Conv2D<T>(clsNarrow, clsNarrow, kernelSize: 1);
        _regionHead = new Conv2D<T>(clsNarrow, 1, kernelSize: 1);
        _affinityHead = new Conv2D<T>(clsNarrow, 1, kernelSize: 1);

        // Every layer, the new decoder norms included, starts in inference mode, as the backbone does: prediction
        // must not read or update batch statistics. Training switches the mode and restores it.
        SetTrainingMode(false);
    }

    private const int MinimumWideClassifier = 16;
    private const int MinimumNarrowClassifier = 8;

    private static int GetHiddenDim(ModelSize size) => size switch
    {
        ModelSize.Nano => 64,
        ModelSize.Small => 128,
        ModelSize.Medium => 256,
        ModelSize.Large => 384,
        ModelSize.XLarge => 512,
        _ => throw new ArgumentOutOfRangeException(nameof(size), size, "CRAFT has no decoder width for this model size."),
    };

    /// <inheritdoc/>
    public override void SetTrainingMode(bool training)
    {
        base.SetTrainingMode(training);
        if (_up4FuseNorm is null) return;
        foreach (var merge in Merges)
        {
            merge.ReduceNorm.SetTrainingMode(training);
            merge.FuseNorm.SetTrainingMode(training);
        }
    }

    /// <inheritdoc/>
    protected override List<Tensor<T>> Forward(Tensor<T> input)
    {
        // Extract multi-scale backbone features
        var features = EnsureBackbone.ExtractFeatures(input);
        // The decoder reads five taps (fc7, conv5_2, conv4_2, conv3_2, conv2_2). Checked here rather than in the
        // constructor because Backbone is a protected field a derived detector can replace afterwards.
        if (features.Count < 5)
            throw new InvalidOperationException(
                $"CRAFT's decoder needs five backbone feature maps, but {Backbone?.GetType().Name ?? "the backbone"} "
                + $"returned {features.Count}.");

        // craft.py: y = upconv1(cat(fc7, conv5_2)); then for each finer tap, y = upconv(cat(interpolate(y), tap)).
        var merges = Merges;
        var y = DoubleConv(merges[0], CvTensorOps<T>.ConcatChannels(features[^1], features[^2]));
        y = DoubleConv(merges[1], UpsampleAndConcat(y, features[^3]));
        y = DoubleConv(merges[2], UpsampleAndConcat(y, features[^4]));
        y = DoubleConv(merges[3], UpsampleAndConcat(y, features[^5]));

        foreach (var conv in ClassifierConvolutions) y = ApplyReLU(conv.Forward(y));

        // The region and affinity scores are conv_cls's raw outputs: the reference has no sigmoid, and its
        // thresholds (text 0.7, low text 0.4, link 0.4) read these maps directly.
        return new List<Tensor<T>> { _regionHead.Forward(y), _affinityHead.Forward(y) };
    }

    private Tensor<T> DoubleConv((Conv2D<T> Reduce, BatchNorm2D<T> ReduceNorm, Conv2D<T> Fuse, BatchNorm2D<T> FuseNorm) merge,
        Tensor<T> x)
    {
        x = ApplyReLU(merge.ReduceNorm.Forward(merge.Reduce.Forward(x)));
        return ApplyReLU(merge.FuseNorm.Forward(merge.Fuse.Forward(x)));
    }

    /// <summary>The region and affinity maps <c>[B, 1, H/2, W/2]</c> of images <c>[B, 3, H, W]</c>.</summary>
    internal List<Tensor<T>> Maps(Tensor<T> images) => Forward(images);

    /// <summary>
    /// Loads a CRAFT-pytorch state dict (<c>basenet.slice1.0.weight</c> ... <c>upconv1.conv.0.weight</c> ...
    /// <c>conv_cls.8.weight</c>, without the <c>module.</c> prefix DataParallel adds) into the layers.
    /// </summary>
    internal void LoadTorchWeights(Func<string, int[], double[]> read)
        => LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource.From(read));

    /// <summary>Loads a CRAFT-pytorch state dict straight from <paramref name="source"/> into the layers.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        // Preflight before any live weight changes: a checkpoint of another decoder width must be rejected before the
        // backbone is overwritten. The first decoder kernel, upconv1.conv.0 [h, c4 + c3, 1, 1], fixes the width.
        var outputChannels = EnsureBackbone.OutputChannels;
        var firstKernel = new[] { _hiddenDim, outputChannels[4] + outputChannels[3], 1, 1 };
        var recorded = source.ShapeOf("upconv1.conv.0.weight");
        if (recorded is not null)
        {
            if (!recorded.Select(d => (int)d).SequenceEqual(firstKernel))
                throw new System.IO.InvalidDataException(
                    $"The checkpoint's upconv1.conv.0.weight is [{string.Join(", ", recorded)}], but this CRAFT expects "
                    + $"[{string.Join(", ", firstKernel)}] (decoder width {_hiddenDim}); choose the matching model size.");
        }
        else
        {
            // Without shape metadata, reading the kernel at the expected shape checks its value count (and throws
            // InvalidDataException on a mismatch) before anything is copied.
            if (source.TryRead("upconv1.conv.0.weight", firstKernel) is null)
                throw new System.IO.InvalidDataException("The checkpoint has no upconv1.conv.0.weight.");
        }

        // The lazy convolutions size themselves on their first forward.
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            Forward(new Tensor<T>(new[] { 1, 3, 32, 32 }));
        ((VGG16BNBackbone<T>)EnsureBackbone).LoadTorchWeights(source.WithPrefix("basenet."));

        void Conv(Conv2D<T> conv, string name, int outputs, int inputs, int kernel)
            => AiDotNet.TextToSpeech.CodecBased.TorchParameters.Conv2d(conv.Layer, source, name + ".weight",
                new[] { outputs, inputs, kernel, kernel }, name + ".bias");
        void Norm(BatchNorm2D<T> norm, string name, int channels)
            => AiDotNet.TextToSpeech.CodecBased.TorchParameters.BatchNorm(norm.Layer, source, name + ".", channels);

        int h = _hiddenDim;
        var c = EnsureBackbone.OutputChannels;
        int[] mids = { h, h / 2, h / 4, h / 8 };
        int[] outs = { h / 2, h / 4, h / 8, h / 16 };
        int[] inputs = { c[4] + c[3], outs[0] + c[2], outs[1] + c[1], outs[2] + c[0] };
        var merges = Merges;
        for (int i = 0; i < merges.Length; i++)
        {
            string prefix = $"upconv{i + 1}.conv.";
            Conv(merges[i].Reduce, prefix + "0", mids[i], inputs[i], 1);
            Norm(merges[i].ReduceNorm, prefix + "1", mids[i]);
            Conv(merges[i].Fuse, prefix + "3", outs[i], mids[i], 3);
            Norm(merges[i].FuseNorm, prefix + "4", outs[i]);
        }
        int clsWide = Math.Max(MinimumWideClassifier, h / 16);
        int clsNarrow = Math.Max(MinimumNarrowClassifier, h / 32);
        Conv(_cls0, "conv_cls.0", clsWide, outs[3], 3);
        Conv(_cls2, "conv_cls.2", clsWide, clsWide, 3);
        Conv(_cls4, "conv_cls.4", clsNarrow, clsWide, 3);
        Conv(_cls6, "conv_cls.6", clsNarrow, clsNarrow, 1);

        // conv_cls.8 is [2, clsNarrow, 1, 1]: row 0 is the region score, row 1 the affinity score.
        int width = clsNarrow;
        var weight = source.Read("conv_cls.8.weight", new[] { 2, width, 1, 1 });
        var bias = source.Read("conv_cls.8.bias", new[] { 2 });
        foreach (var (head, row) in new[] { (_regionHead, 0), (_affinityHead, 1) })
        {
            var rowWeight = weight.Skip(row * width).Take(width).ToArray();
            var rowBias = new[] { bias[row] };
            var rowSource = AiDotNet.ModelLoading.TorchTensorSource.From(
                (name, _) => name == "weight" ? rowWeight : rowBias);
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.Conv2d(head.Layer, rowSource, "weight",
                new[] { 1, width, 1, 1 }, "bias");
        }
    }

    /// <inheritdoc/>
    /// <summary>Reference low-text threshold on the region score (Baek et al. 2019).</summary>
    internal const double LowTextThreshold = 0.4;

    /// <summary>The reference optimizer (CRAFT-pytorch training code; the paper names none): Adam at learning rate 1e-4.</summary>
    protected override AiDotNet.Interfaces.IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateTrainingOptimizer() => PaperAdam(1e-4);

    /// <summary>
    /// The batch of EasyOCR's CRAFT trainer (trainer/craft/config/syn_train.yaml: <c>batch_size: 5</c>), a reproduction by others:
    /// the paper names none and the authors did not release their training code.
    /// </summary>
    private protected override int SampleBatchSize => 5;

    /// <summary>
    /// CRAFT's objective (Baek et al. 2019, Eq. 1): <c>L = sum_p S_c(p) (|S_r(p) - S_r*(p)|^2 + |S_a(p) - S_a*(p)|^2)</c>,
    /// averaged over pixels. The targets are Gaussian heatmaps from <see cref="BuildTargets"/>. The confidence
    /// <c>S_c</c> is 1 because the targets come from annotated boxes, not from an interim model's pseudo-labels.
    /// </summary>
    protected override Tensor<T> TextDetectionLoss(List<Tensor<T>> outputs, TextDetectionTrainingBatch targets,
        int imageWidth, int imageHeight)
    {
        var region = outputs[0];
        var affinity = outputs[1];
        int batch = region.Shape[0], mapHeight = region.Shape[2], mapWidth = region.Shape[3];
        var regions = new List<double[][,]>();
        var affinities = new List<double[][,]>();
        for (int b = 0; b < batch; b++)
        {
            var (regionTarget, affinityTarget) = BuildTargets(targets[b], imageWidth, imageHeight, mapWidth, mapHeight);
            regions.Add(new[] { regionTarget });
            affinities.Add(new[] { affinityTarget });
        }
        var regionError = Engine.TensorSquare(Engine.TensorSubtract(region, MapTensor(regions)));
        var affinityError = Engine.TensorSquare(Engine.TensorSubtract(affinity, MapTensor(affinities)));
        return Engine.TensorMultiplyScalar(Engine.ReduceSum(Engine.TensorAdd(regionError, affinityError), null), NumOps.FromDouble(1.0 / region.Length));
    }

    /// <summary>
    /// CRAFT's ground truth for one image (Baek et al. 2019, Section 3.1, Fig. 3), in map pixels:
    /// <list type="bullet">
    /// <item>Each word quad is split along its reading direction into character boxes. The number of boxes is
    /// the transcription's non-space length, or the quad's aspect ratio when there is no transcription,
    /// following the paper's length-based weak-supervision split.</item>
    /// <item>The region map has a Gaussian warped into each character box.</item>
    /// <item>The affinity map has a Gaussian in the box joining the upper and lower triangle centres of each
    /// pair of adjacent characters, the triangles being cut by the character box's diagonals.</item>
    /// </list>
    /// </summary>
    internal static (double[,] Region, double[,] Affinity) BuildTargets(IReadOnlyList<TextPolygonTarget> polygons,
        int imageWidth, int imageHeight, int mapWidth, int mapHeight)
    {
        var region = new double[mapHeight, mapWidth];
        var affinity = new double[mapHeight, mapWidth];
        foreach (var target in polygons)
        {
            var polygon = ToMap(target, imageWidth, imageHeight, mapWidth, mapHeight);
            if (TextTargetGeometry.Area(polygon) < 1.0) continue;
            var quad = ReadingOrderQuad(polygon.Length == 4 ? polygon : TextTargetGeometry.MinAreaRectangle(polygon));
            var (tl, tr, br, bl) = (quad[0], quad[1], quad[2], quad[3]);
            double length = Distance(tl, tr), thickness = Distance(tl, bl);
            int count = target.Transcription is { } text && text.Any(ch => !char.IsWhiteSpace(ch))
                ? text.Count(ch => !char.IsWhiteSpace(ch))
                : Math.Max(1, (int)Math.Round(length / Math.Max(thickness, 1e-6)));

            (double X, double Y) Lerp((double X, double Y) a, (double X, double Y) b, double t) => (a.X + ((b.X - a.X) * t), a.Y + ((b.Y - a.Y) * t));
            var characters = Enumerable.Range(0, count).Select(k => new[]
            {
                Lerp(tl, tr, (double)k / count), Lerp(tl, tr, (double)(k + 1) / count),
                Lerp(bl, br, (double)(k + 1) / count), Lerp(bl, br, (double)k / count),
            }).ToArray();
            foreach (var character in characters) TextTargetGeometry.SplatGaussian(region, character);

            for (int k = 0; k + 1 < characters.Length; k++)
            {
                var (upperA, lowerA) = TriangleCentres(characters[k]);
                var (upperB, lowerB) = TriangleCentres(characters[k + 1]);
                TextTargetGeometry.SplatGaussian(affinity, new[] { upperA, upperB, lowerB, lowerA });
            }
        }
        return (region, affinity);
    }

    private static double Distance((double X, double Y) a, (double X, double Y) b)
        => Math.Sqrt(((b.X - a.X) * (b.X - a.X)) + ((b.Y - a.Y) * (b.Y - a.Y)));

    /// <summary>
    /// Orders a quad clockwise on screen from its top-left corner, then rotates the order so the first edge is
    /// the longer side, which is the reading direction for horizontal and rotated words alike.
    /// </summary>
    private static (double X, double Y)[] ReadingOrderQuad(IReadOnlyList<(double X, double Y)> quad)
    {
        var points = quad.ToArray();
        // y grows downwards, so a clockwise-on-screen quad has positive shoelace area.
        if (TextTargetGeometry.SignedArea(points) < 0) Array.Reverse(points);
        int start = 0;
        for (int i = 1; i < 4; i++) if (points[i].X + points[i].Y < points[start].X + points[start].Y) start = i;
        if (Distance(points[start], points[(start + 1) % 4]) < Distance(points[start], points[(start + 3) % 4]))
            start = (start + 3) % 4;
        return Enumerable.Range(0, 4).Select(i => points[(start + i) % 4]).ToArray();
    }

    /// <summary>The centres of the triangles above and below the intersection of a character box's diagonals.</summary>
    private static ((double X, double Y) Upper, (double X, double Y) Lower) TriangleCentres(IReadOnlyList<(double X, double Y)> box)
    {
        double cx = box.Average(p => p.X), cy = box.Average(p => p.Y);
        return (((box[0].X + box[1].X + cx) / 3, (box[0].Y + box[1].Y + cy) / 3),
                ((box[2].X + box[3].X + cx) / 3, (box[2].Y + box[3].Y + cy) / 3));
    }
    /// <summary>Reference link threshold on the affinity score.</summary>
    internal const double LinkThreshold = 0.4;

    /// <inheritdoc />
    protected override List<TextRegion<T>> PostProcess(
        List<Tensor<T>> outputs,
        int imageWidth,
        int imageHeight,
        double confidenceThreshold)
    {
        var regionScore = outputs[0];
        var affinityScore = outputs[1];

        int scoreH = regionScore.Shape[2];
        int scoreW = regionScore.Shape[3];
        int mapSize = scoreH * scoreW;
        double[] regionData = ConversionsHelper.ToDoubles<T>((regionScore.IsContiguous ? regionScore : regionScore.Contiguous()).AsSpan().Slice(0, mapSize));
        double[] affinityData = ConversionsHelper.ToDoubles<T>((affinityScore.IsContiguous ? affinityScore : affinityScore.Contiguous()).AsSpan().Slice(0, mapSize));

        // Scale factors from score map to original image
        double scaleX = (double)imageWidth / scoreW;
        double scaleY = (double)imageHeight / scoreH;

        // The reference decoder (Baek et al. 2019, getDetBoxes) uses three thresholds: a pixel belongs to
        // text when its region score exceeds low_text (0.4) or its affinity exceeds link (0.4); a component
        // survives only if its PEAK region score reaches the text threshold (0.7, here the caller's
        // confidence threshold). One shared threshold on both maps, as before, is none of these.
        var textMask = new bool[scoreH, scoreW];
        var linkOnly = new bool[scoreH, scoreW];
        for (int h = 0; h < scoreH; h++)
        {
            int rowBase = h * scoreW;
            for (int w = 0; w < scoreW; w++)
            {
                bool text = regionData[rowBase + w] > LowTextThreshold;
                bool link = affinityData[rowBase + w] > LinkThreshold;
                textMask[h, w] = text || link;
                linkOnly[h, w] = link && !text;
            }
        }

        // Find connected components
        var components = FindConnectedComponents(textMask, scoreH, scoreW);

        // Convert components to text regions; the raw mean region score ranks them for the detection limit.
        var pending = new List<(List<(double X, double Y)> Polygon, double RawScore)>();

        foreach (var component in components)
        {
            if (component.Count < 10) // Filter very small regions
                continue;

            // The reported confidence is the component's mean region score, bounded to [0, 1]: the scores are raw
            // conv outputs (the reference thresholds read them directly), but a confidence is a unit-range value.
            var (_, _, _, _, avgConfidence) = GetComponentStats(
                component, regionData, scoreW, scaleX, scaleY);

            double peak = double.NegativeInfinity;
            for (int i = 0; i < component.Count; i++)
            {
                var p = component[i];
                double val = regionData[p.H * scoreW + p.W];
                if (val > peak) peak = val;
            }
            if (peak < confidenceThreshold)
                continue;

            // The reference boxes the component minus its link-only pixels, dilated by a size-dependent
            // square kernel of side 1 + niter, niter = int(sqrt(size * min(w, h) / (w * h)) * 2), and then
            // takes the minimum-area rectangle; a dilation of side k grows each side by floor(k / 2).
            var character = component.Where(p => !linkOnly[p.H, p.W]).ToList();
            int boxW = component.Max(p => p.W) - component.Min(p => p.W) + 1;
            int boxH = component.Max(p => p.H) - component.Min(p => p.H) + 1;
            int niter = (int)(Math.Sqrt(component.Count * (double)Math.Min(boxW, boxH) / ((double)boxW * boxH)) * 2);
            int dilationPixels = (1 + niter) / 2; // floor((1 + niter) / 2) whole pixels, as the reference
            double dilation = dilationPixels;
            var polygon = TextBoxGeometry.MinAreaRectangle(character.Count > 0 ? character : component, (_, _) => dilation)
                .Select(p => (X: Math.Min(Math.Max(p.X * scaleX, 0.0), imageWidth),
                              Y: Math.Min(Math.Max(p.Y * scaleY, 0.0), imageHeight)))
                .ToList();

            if (polygon.Count >= 4)
            {
                pending.Add((polygon, avgConfidence));
            }
        }

        // Limit to max detections
        IEnumerable<(List<(double X, double Y)> Polygon, double RawScore)> kept = pending;
        if (pending.Count > Options.MaxDetections)
            kept = pending.OrderByDescending(r => r.RawScore).Take(Options.MaxDetections);

        var keptList = kept.ToList();
        var regions = new List<TextRegion<T>>(keptList.Count);
        if (keptList.Count > 0)
        {
            int totalValues = 0;
            for (int i = 0; i < keptList.Count; i++)
                totalValues += keptList[i].Polygon.Count * 2 + 1;
            var values = new double[totalValues];
            int offset = 0;
            for (int i = 0; i < keptList.Count; i++)
            {
                var poly = keptList[i].Polygon;
                for (int j = 0; j < poly.Count; j++)
                {
                    values[offset++] = poly[j].X;
                    values[offset++] = poly[j].Y;
                }
                values[offset++] = Math.Min(1.0, Math.Max(0.0, keptList[i].RawScore));
            }
            var converted = ConversionsHelper.FromDoubles<T>(values);
            offset = 0;
            for (int i = 0; i < keptList.Count; i++)
            {
                int pCount = keptList[i].Polygon.Count;
                var polyT = new List<(T X, T Y)>(pCount);
                for (int j = 0; j < pCount; j++)
                {
                    polyT.Add((converted[offset], converted[offset + 1]));
                    offset += 2;
                }
                var confT = converted[offset++];
                var region = TextRegion<T>.FromPolygon(polyT, confT);
                region.RegionType = TextRegionType.Word;
                regions.Add(region);
            }
        }

        return regions;
    }

    /// <inheritdoc/>
    protected override long GetHeadParameterCount()
    {
        return Merges.Sum(m => m.Reduce.GetParameterCount() + m.ReduceNorm.GetParameterCount()
                               + m.Fuse.GetParameterCount() + m.FuseNorm.GetParameterCount())
               + ClassifierConvolutions.Sum(conv => conv.GetParameterCount())
               + _regionHead.GetParameterCount()
               + _affinityHead.GetParameterCount();
    }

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
        if (magic != 0x43524146) // "CRAF" in ASCII
        {
            throw new InvalidDataException($"Invalid CRAFT model file. Expected magic 0x43524146, got 0x{magic:X8}");
        }

        int version = reader.ReadInt32();
        if (version is not (3 or 4))
        {
            throw new InvalidDataException($"Unsupported CRAFT model version: {version}. Version 1 files use the former ResNet backbone layout and version 2 files the former single-convolution decoder, neither of which can be read as the current CRAFT U-network; re-save or re-export the weights with this version.");
        }

        string name = reader.ReadString();
        int hiddenDim = reader.ReadInt32();

        if (name != Name)
        {
            throw new InvalidOperationException(
                $"CRAFT configuration mismatch. Expected name={Name}, got name={name}");
        }

        if (hiddenDim != _hiddenDim)
        {
            throw new InvalidOperationException(
                $"CRAFT configuration mismatch. Expected hiddenDim={_hiddenDim}, got hiddenDim={hiddenDim}");
        }

        // Version 3 sized the classifier h/16 and h/32 without a minimum. Checked before any parameter is read, so a
        // rejected file leaves the model as it was.
        if (version == 3 && (hiddenDim / 16 < MinimumWideClassifier || hiddenDim / 32 < MinimumNarrowClassifier))
        {
            throw new InvalidDataException(
                $"This version 3 CRAFT file cannot be loaded: the model must be retrained. Its classifier has {hiddenDim / 16} and "
                + $"{hiddenDim / 32} channels, too few to train reliably, so CRAFT now uses "
                + $"{Math.Max(MinimumWideClassifier, hiddenDim / 16)} and {Math.Max(MinimumNarrowClassifier, hiddenDim / 32)}, "
                + "and the saved weights do not fit those layers.");
        }

        // Read component weights
        EnsureBackbone.ReadParameters(reader);
        foreach (var (_, read) in HeadParts()) read(reader);
    }

    /// <inheritdoc/>
    public override void SaveWeights(string path)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);

        // Write header
        writer.Write(0x43524146); // "CRAF" in ASCII
        // Version 3: VGG16-BN backbone cut as CRAFT's basenet, and the CRAFT U-network decoder. Version 4: the classifier
        // has at least 16 and 8 channels.
        writer.Write(4);
        writer.Write(Name);
        writer.Write(_hiddenDim);

        // Write component weights
        EnsureBackbone.WriteParameters(writer);
        foreach (var (write, _) in HeadParts()) write(writer);
    }

    private IEnumerable<(Action<BinaryWriter> Write, Action<BinaryReader> Read)> HeadParts()
    {
        foreach (var (reduce, reduceNorm, fuse, fuseNorm) in Merges)
        {
            yield return (reduce.WriteParameters, reduce.ReadParameters);
            yield return (reduceNorm.WriteParameters, reduceNorm.ReadParameters);
            yield return (fuse.WriteParameters, fuse.ReadParameters);
            yield return (fuseNorm.WriteParameters, fuseNorm.ReadParameters);
        }
        foreach (var conv in ClassifierConvolutions) yield return (conv.WriteParameters, conv.ReadParameters);
        yield return (_regionHead.WriteParameters, _regionHead.ReadParameters);
        yield return (_affinityHead.WriteParameters, _affinityHead.ReadParameters);
    }

    /// <summary>
    /// Elementwise ReLU, delegated to the engine.
    /// </summary>
    /// <remarks>
    /// This was a scalar loop that read each element out to <c>double</c> and wrote a fresh
    /// tensor. Arithmetically identical, but it severed the autodiff tape: the gradient chain
    /// stopped here, so every trainable layer UPSTREAM of this call received no gradient and
    /// silently never trained. The engine op records itself on the tape.
    /// </remarks>
    private Tensor<T> ApplyReLU(Tensor<T> x) => Engine.ReLU(x);

    private Tensor<T> UpsampleAndConcat(Tensor<T> x, Tensor<T> skip)
        // Upsample to the skip connection's resolution, then stack along channels. Tape-visible, so
        // the decoder's gradient reaches the backbone through every skip.
        => CvTensorOps<T>.ConcatChannels(BilinearUpsample(x, skip.Shape[2], skip.Shape[3]), skip);

    private Tensor<T> BilinearUpsample(Tensor<T> x, int targetH, int targetW)
        // craft.py's F.interpolate(mode='bilinear', align_corners=False): the half-pixel source mapping
        // (dst + 0.5) * in / out - 0.5, not the asymmetric dst * in / out, which shifted every heat map by half
        // an input pixel per upsampling. The engine's tape-visible bilinear interpolation blends the two neighbours per
        // axis, instead of a dense [out, in] interpolation matrix per axis.
        => Engine.Interpolate(x, new[] { targetH, targetW }, InterpolateMode.Bilinear, alignCorners: false);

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

            // 4-connected neighbors
            stack.Push((h - 1, w));
            stack.Push((h + 1, w));
            stack.Push((h, w - 1));
            stack.Push((h, w + 1));
        }
    }

    private static (double minX, double minY, double maxX, double maxY, double avgConf) GetComponentStats(
        List<(int H, int W)> component,
        double[] regionData,
        int scoreW,
        double scaleX,
        double scaleY)
    {
        double minX = double.MaxValue, minY = double.MaxValue;
        double maxX = double.MinValue, maxY = double.MinValue;
        double sumConf = 0;

        foreach (var (h, w) in component)
        {
            double x = w * scaleX;
            double y = h * scaleY;

            minX = Math.Min(minX, x);
            minY = Math.Min(minY, y);
            maxX = Math.Max(maxX, x);
            maxY = Math.Max(maxY, y);

            sumConf += regionData[h * scoreW + w];
        }

        return (minX, minY, maxX, maxY, sumConf / component.Count);
    }

}
