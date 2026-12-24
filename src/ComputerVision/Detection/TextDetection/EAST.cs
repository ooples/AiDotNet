using System.IO;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Detection.TextDetection;

/// <summary>
/// EAST (Efficient and Accurate Scene Text) detector.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> EAST finds the words in a photograph in one pass. For every fourth pixel it says how likely
/// text is there and where the edges of that word are; the many answers for one word are then merged into one.</para>
/// <para>
/// The network is the paper's: VGG16's maps after pooling-2 to pooling-5, merged from the coarsest to the finest (Fig. 3), then a
/// score map and either four distances and an angle (RBOX) or eight corner offsets (QUAD) at a quarter of the image's size. The
/// authors published no code. What the paper leaves open follows the MIT-licensed SakuraRiven/EAST, whose weights
/// (<c>east_vgg16.pth</c>) <see cref="LoadWeightsAsync"/> reads. <see cref="EASTOptions{T}"/> has every setting.
/// </para>
/// <para>Reference: Zhou et al., "EAST: An Efficient and Accurate Scene Text Detector", CVPR 2017</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("EAST: An Efficient and Accurate Scene Text Detector",
    "https://arxiv.org/abs/1704.03155",
    Year = 2017,
    Authors = "Xinyu Zhou, Cong Yao, He Wen, Yuzhi Wang, Shuchang Zhou, Weiran He, Jiajun Liang")]
public partial class EAST<T> : TextDetectorBase<T>
{
    private const int WeightFileMagic = 0x45415354; // "EAST" in ASCII
    private const int WeightFileVersion = 3;

    /// <summary>The output maps have one cell per four pixels, at the pixels (4x, 4y).</summary>
    private const int Stride = 4;

    /// <summary>The coarsest feature map's stride, which both sides of the network's input are a multiple of.</summary>
    private const int CoarsestStride = 32;

    /// <summary>Output channels of merging stages 2, 3 and 4 (Fig. 3).</summary>
    private static readonly int[] StageChannels = { 128, 64, 32 };

    private const int FinalChannels = 32;

    // Merging stages 2-4 (Eq. 2): conv1x1, then conv3x3 over [unpool(h); f]. One field per module: parameter discovery does not
    // look inside an array of tuples.
    private readonly Conv2D<T> _reduce2, _reduce3, _reduce4, _fuse2, _fuse3, _fuse4;
    private readonly BatchNorm2D<T> _reduceNorm2, _reduceNorm3, _reduceNorm4, _fuseNorm2, _fuseNorm3, _fuseNorm4;

    // g4 = conv3x3(h4) (Eq. 1).
    private readonly Conv2D<T> _finalConv;
    private readonly BatchNorm2D<T> _finalNorm;
    private readonly Conv2D<T> _scoreHead;
    private readonly Conv2D<T> _geometryHead;

    [Scratch]
    private readonly EASTSettings _settings;

    private (Conv2D<T> Conv, BatchNorm2D<T> Norm)[] NormalizedConvolutions => new[]
    {
        (_reduce2, _reduceNorm2), (_fuse2, _fuseNorm2), (_reduce3, _reduceNorm3), (_fuse3, _fuseNorm3),
        (_reduce4, _reduceNorm4), (_fuse4, _fuseNorm4), (_finalConv, _finalNorm),
    };

    /// <inheritdoc/>
    public override string Name => "EAST";

    /// <summary>Creates an EAST with random weights.</summary>
    /// <param name="options">The options; <see cref="EASTOptions{T}"/> has EAST's own settings.</param>
    /// <exception cref="ArgumentException">A setting is out of range, or two do not fit together.</exception>
    public EAST(TextDetectionOptions<T> options) : base(options)
    {
        _settings = EASTSettings.Create(options);
        var random = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();
        Backbone = _settings.ResNet is { } variant
            ? new ResNet<T>(options: new ResNetBackboneOptions { Variant = variant })
            : new VGG16Backbone<T>(new VGG16BackboneOptions { BatchNormalization = _settings.BatchNormalization, Seed = random.Next() });
        var f = Backbone.OutputChannels; // finest first: f4, f3, f2, f1

        // Kaiming's normal rule over the outputs with zero biases, as the backbone starts.
        Conv2D<T> Convolution(int inputs, int outputs, int kernel)
        {
            var conv = new Conv2D<T>(inputs, outputs, kernel, padding: kernel / 2, xavier: random);
            CvTensorOps<T>.FillNormal(conv.Layer.GetFilters(), random, Math.Sqrt(2.0 / ((double)outputs * kernel * kernel)));
            return conv;
        }

        _reduce2 = Convolution(f[3] + f[2], StageChannels[0], 1);
        _reduceNorm2 = new BatchNorm2D<T>(StageChannels[0]);
        _fuse2 = Convolution(StageChannels[0], StageChannels[0], 3);
        _fuseNorm2 = new BatchNorm2D<T>(StageChannels[0]);
        _reduce3 = Convolution(StageChannels[0] + f[1], StageChannels[1], 1);
        _reduceNorm3 = new BatchNorm2D<T>(StageChannels[1]);
        _fuse3 = Convolution(StageChannels[1], StageChannels[1], 3);
        _fuseNorm3 = new BatchNorm2D<T>(StageChannels[1]);
        _reduce4 = Convolution(StageChannels[1] + f[0], StageChannels[2], 1);
        _reduceNorm4 = new BatchNorm2D<T>(StageChannels[2]);
        _fuse4 = Convolution(StageChannels[2], StageChannels[2], 3);
        _fuseNorm4 = new BatchNorm2D<T>(StageChannels[2]);
        _finalConv = Convolution(StageChannels[2], FinalChannels, 3);
        _finalNorm = new BatchNorm2D<T>(FinalChannels);
        _scoreHead = Convolution(FinalChannels, 1, 1);
        _geometryHead = Convolution(FinalChannels, GeometryChannels, 1);
        SetTrainingMode(false);
    }

    private int GeometryChannels => _settings.RotatedBoxes ? 5 : 8;

    private protected override double PublishedConfidenceThreshold => 0.9;

    /// <inheritdoc/>
    public override void SetTrainingMode(bool training)
    {
        base.SetTrainingMode(training);
        if (_finalNorm is null) return;
        foreach (var (_, norm) in NormalizedConvolutions) norm.SetTrainingMode(training);
    }

    private protected override (int Height, int Width) NetworkSize(int imageHeight, int imageWidth)
    {
        if (ConfiguredInputSize() is { } size)
        {
            if (size.Height % CoarsestStride != 0 || size.Width % CoarsestStride != 0)
                throw new ArgumentException($"EAST needs an InputSize of multiples of {CoarsestStride}; got {size.Height}x{size.Width}.", nameof(Options.InputSize));
            return size;
        }
        return (Math.Max(imageHeight / CoarsestStride, 1) * CoarsestStride, Math.Max(imageWidth / CoarsestStride, 1) * CoarsestStride);
    }

    /// <inheritdoc/>
    /// <remarks>The parameters do not depend on the image's size, so the smallest one serves.</remarks>
    protected override int[] DeferredParameterProbeShape => new[] { 1, 3, CoarsestStride, CoarsestStride };

    /// <summary>
    /// Resizes the images (0 to 255) as Pillow's bilinear filter does and scales each channel to 0..1, minus the mean, divided by
    /// the standard deviation.
    /// </summary>
    protected override Tensor<T> Preprocess(Tensor<T> image)
    {
        if (image.Shape[image.Rank - 3] != 3)
            throw new ArgumentException($"EAST takes images with three channels; got {image.Shape[image.Rank - 3]}.", nameof(image));
        var (height, width) = NetworkSize(image.Shape[image.Rank - 2], image.Shape[image.Rank - 1]);
        var batched = image.Rank == 3 ? Engine.Reshape(image, new[] { 1, image.Shape[0], image.Shape[1], image.Shape[2] }) : image;
        var scaled = Engine.TensorMultiplyScalar(CvTensorOps<T>.ResizePillow(batched, height, width), NumOps.FromDouble(1.0 / 255.0));
        var prepared = CvTensorOps<T>.NormalizeChannels(scaled, _settings.Mean, _settings.Deviation);
        NoteResolvedInput(prepared);
        return prepared;
    }

    /// <summary>The loss a training step minimizes, without taking the step.</summary>
    internal Tensor<T> TrainingLoss(Tensor<T> images, TextDetectionTrainingBatch targets, int imageWidth, int imageHeight)
        => TextDetectionLoss(Forward(Preprocess(images)), targets, imageWidth, imageHeight);

    /// <inheritdoc/>
    protected override List<Tensor<T>> Forward(Tensor<T> input)
    {
        var features = EnsureBackbone.ExtractFeatures(input); // f4 (1/4) to f1 (1/32)
        var convolutions = NormalizedConvolutions;
        Tensor<T> Apply(int i, Tensor<T> x) => Engine.ReLU(convolutions[i].Norm.Forward(convolutions[i].Conv.Forward(x)));

        var h = features[features.Count - 1];
        for (int i = 0; i < StageChannels.Length; i++)
        {
            var skip = features[features.Count - 2 - i];
            var unpooled = Engine.Interpolate(h, new[] { skip.Shape[2], skip.Shape[3] }, InterpolateMode.Bilinear, alignCorners: true);
            h = Apply((2 * i) + 1, Apply(2 * i, CvTensorOps<T>.ConcatChannels(unpooled, skip)));
        }
        var g = Apply(convolutions.Length - 1, h);
        return new List<Tensor<T>> { Engine.Sigmoid(_scoreHead.Forward(g)), BoundGeometry(_geometryHead.Forward(g)) };
    }

    /// <summary>
    /// The geometry in pixels of the network's input. RBOX: the distances to the top, right, bottom and left edge are
    /// <c>sigmoid * <see cref="EASTOptions{T}.MaximumDistance"/></c> and the angle, by which the rectangle is turned clockwise in
    /// the image, is <c>(sigmoid - 0.5) * pi</c>. QUAD: the offsets are the layer's own output.
    /// </summary>
    private Tensor<T> BoundGeometry(Tensor<T> raw)
    {
        if (!_settings.RotatedBoxes) return raw;
        int b = raw.Shape[0], h = raw.Shape[2], w = raw.Shape[3];
        var bounded = Engine.Sigmoid(raw);
        var distances = Engine.TensorMultiplyScalar(Engine.TensorSlice(bounded, new[] { 0, 0, 0, 0 }, new[] { b, 4, h, w }),
            NumOps.FromDouble(_settings.MaximumDistance));
        var angle = Engine.TensorMultiplyScalar(
            Engine.TensorAddScalar(Engine.TensorSlice(bounded, new[] { 0, 4, 0, 0 }, new[] { b, 1, h, w }), NumOps.FromDouble(-0.5)),
            NumOps.FromDouble(Math.PI));
        return Engine.TensorConcatenate(new[] { distances, angle }, 1);
    }

    /// <summary>A quadrilateral with the sum of its merged pixels' scores, which orders the suppression, and their number.</summary>
    private sealed class MergedQuad
    {
        public MergedQuad((double X, double Y)[] corners, double score) => (Corners, Score, Pixels) = (corners, score, 1);

        public (double X, double Y)[] Corners { get; }
        public double Score { get; private set; }
        public int Pixels { get; private set; }

        /// <summary>Averages the corners weighted by the scores.</summary>
        public void Merge((double X, double Y)[] corners, double score)
        {
            double total = Score + score;
            for (int k = 0; k < Corners.Length; k++)
                Corners[k] = (((Corners[k].X * Score) + (corners[k].X * score)) / total, ((Corners[k].Y * Score) + (corners[k].Y * score)) / total);
            (Score, Pixels) = (total, Pixels + 1);
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// A quadrilateral with two or more corners outside the image is dropped. The rest go through locality-aware suppression
    /// (Algorithm 1). A region's confidence is the mean score of the pixels merged into it.
    /// </remarks>
    protected override List<TextRegion<T>> PostProcess(List<Tensor<T>> outputs, int imageWidth, int imageHeight, double confidenceThreshold)
    {
        var score = outputs[0];
        int mapHeight = score.Shape[2], mapWidth = score.Shape[3];
        double inputHeight = mapHeight * Stride, inputWidth = mapWidth * Stride;
        // A pixel without any score has no weight to be merged with.
        double threshold = Math.Max(confidenceThreshold, 0.0);
        var scores = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(score.ToArray());
        var geometry = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(outputs[1].ToArray());

        var merged = new List<MergedQuad>();
        for (int cell = 0; cell < mapHeight * mapWidth; cell++)
        {
            double s = scores[cell];
            if (!(s > threshold)) continue;
            var corners = DecodeGeometry(geometry, cell, mapHeight * mapWidth, Stride * (cell % mapWidth), Stride * (cell / mapWidth));
            if (corners.Count(p => p.X < 0 || p.X >= inputWidth || p.Y < 0 || p.Y >= inputHeight) > 1) continue;
            var last = merged.Count > 0 ? merged[merged.Count - 1] : null;
            if (last is not null && Metrics.TextDetectionMetrics<double>.PolygonIoU(last.Corners, corners) > _settings.NmsThreshold) last.Merge(corners, s);
            else merged.Add(new MergedQuad(corners, s));
        }

        var kept = new List<MergedQuad>();
        foreach (var candidate in merged.OrderByDescending(q => q.Score))
        {
            if (kept.Count >= Options.MaxDetections) break;
            if (kept.All(q => Metrics.TextDetectionMetrics<double>.PolygonIoU(q.Corners, candidate.Corners) <= _settings.NmsThreshold)) kept.Add(candidate);
        }

        double scaleX = imageWidth / inputWidth, scaleY = imageHeight / inputHeight;
        return kept.Select(quad =>
        {
            var region = TextRegion<T>.FromPolygon(
                quad.Corners.Select(p => (NumOps.FromDouble(p.X * scaleX), NumOps.FromDouble(p.Y * scaleY))).ToList(),
                NumOps.FromDouble(quad.Score / quad.Pixels));
            region.RegionType = TextRegionType.Word;
            region.RotationAngle = Math.Atan2((quad.Corners[1].Y - quad.Corners[0].Y) * scaleY, (quad.Corners[1].X - quad.Corners[0].X) * scaleX)
                * 180.0 / Math.PI;
            return region;
        }).ToList();
    }

    /// <summary>The corners, from the top left one clockwise, that the pixel (<paramref name="x"/>, <paramref name="y"/>) predicts.</summary>
    private (double X, double Y)[] DecodeGeometry(double[] geometry, int cell, int cells, double x, double y)
    {
        double At(int channel) => geometry[(channel * cells) + cell];
        var corners = new (double X, double Y)[4];
        if (!_settings.RotatedBoxes)
        {
            for (int k = 0; k < 4; k++) corners[k] = (x + At(2 * k), y + At((2 * k) + 1));
            return corners;
        }

        double top = At(0), right = At(1), bottom = At(2), left = At(3), cos = Math.Cos(At(4)), sin = Math.Sin(At(4));
        (double X, double Y) Turn(double u, double v) => (x + (u * cos) - (v * sin), y + (u * sin) + (v * cos));
        corners[0] = Turn(-left, -top);
        corners[1] = Turn(right, -top);
        corners[2] = Turn(right, bottom);
        corners[3] = Turn(-left, bottom);
        return corners;
    }

    /// <summary>The paper's optimizer (Sec. 3.5): Adam from 1e-3, a tenth of it every 27300 minibatches, down to 1e-5.</summary>
    protected override AiDotNet.Interfaces.IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateTrainingOptimizer()
        => PaperAdam(_settings.LearningRate, new AiDotNet.LearningRateSchedulers.StepLRScheduler(_settings.LearningRate,
            stepSize: _settings.DecaySteps, gamma: _settings.DecayFactor, minLearningRate: _settings.MinimumLearningRate));

    /// <summary>
    /// The paper's loss (Sec. 3.4): <c>L = L_s + lambda_g L_g</c>. <c>L_s</c> is the score map's loss. <c>L_g</c> is the mean
    /// over the text pixels: for RBOX <c>-log IoU + lambda_theta (1 - cos(theta - theta*))</c>, for QUAD the smooth L1 loss of
    /// the offsets divided by eight times the quadrilateral's shortest edge.
    /// </summary>
    protected override Tensor<T> TextDetectionLoss(List<Tensor<T>> outputs, TextDetectionTrainingBatch targets, int imageWidth, int imageHeight)
    {
        var score = outputs[0];
        int batch = score.Shape[0], mapHeight = score.Shape[2], mapWidth = score.Shape[3];
        var scores = new List<double[][,]>();
        var geometries = new List<double[][,]>();
        var norms = new List<double[][,]>();
        var masks = new List<double[][,]>();
        for (int b = 0; b < batch; b++)
        {
            var (s, g, n) = BuildTargets(targets[b].Where(t => !t.Ignore).ToList(), imageWidth, imageHeight, mapWidth, mapHeight, _settings.RotatedBoxes, _settings.ShrinkRatio);
            scores.Add(new[] { s });
            geometries.Add(g);
            norms.Add(new[] { n });
            masks.Add(new[] { CountedPixels(targets[b].Where(t => t.Ignore), s, imageWidth, imageHeight) });
        }
        double text = scores.Sum(maps => maps[0].Cast<double>().Sum());
        var y = MapTensor(scores);
        var geometryLoss = _settings.RotatedBoxes
            ? RotatedBoxLoss(outputs[1], MapTensor(geometries), y)
            : QuadLoss(outputs[1], MapTensor(geometries), y, MapTensor(norms));
        double pixels = masks.Sum(maps => maps[0].Cast<double>().Sum());
        return Engine.TensorAdd(ScoreLoss(score, y, text, pixels < y.Length ? MapTensor(masks) : null, pixels), Engine.TensorMultiplyScalar(geometryLoss, NumOps.FromDouble(_settings.GeometryWeight)));
    }

    /// <summary>0 at the pixels of the texts to ignore, except where another text is learned, and 1 elsewhere.</summary>
    private static double[,] CountedPixels(IEnumerable<TextPolygonTarget> ignored, double[,] score, int imageWidth, int imageHeight)
    {
        int height = score.GetLength(0), width = score.GetLength(1);
        var counted = new double[height, width];
        for (int row = 0; row < height; row++) for (int column = 0; column < width; column++) counted[row, column] = 1.0;
        foreach (var target in ignored)
        {
            var pixels = ToMap(target, imageWidth, imageHeight, width, height).Select(p => ((int)p.X, (int)p.Y)).ToArray();
            var filled = TextContourGeometry.Fill(pixels, 0, 0, width, height);
            for (int i = 0; i < filled.Length; i++) if (filled[i] && score[i / width, i % width] == 0) counted[i / width, i % width] = 0.0;
        }
        return counted;
    }

    /// <param name="score">The score map.</param>
    /// <param name="y">Its target.</param>
    /// <param name="text">The number of text pixels.</param>
    /// <param name="mask">1 at the pixels that count and 0 at the others, or null when all count.</param>
    /// <param name="pixels">The number of pixels that count.</param>
    private Tensor<T> ScoreLoss(Tensor<T> score, Tensor<T> y, double text, Tensor<T>? mask, double pixels)
    {
        if (mask is not null) score = Engine.TensorMultiply(score, mask);
        if (_settings.ScoreLoss == EASTScoreLoss.Dice)
        {
            // The Dice coefficient says nothing about a batch without text; the published training skips such a batch.
            if (text <= 0) return Engine.TensorMultiplyScalar(Engine.ReduceSum(score, null), NumOps.Zero);
            var common = Engine.ReduceSum(Engine.TensorMultiply(y, score), null);
            var total = Engine.TensorAddScalar(Engine.ReduceSum(score, null), NumOps.FromDouble(text + 1e-5));
            return Engine.TensorAddScalar(Engine.TensorMultiplyScalar(Engine.TensorDivide(common, total), NumOps.FromDouble(-2.0)), NumOps.One);
        }

        // beta = 1 - |Y*| / |Y| weighs the text pixels, 1 - beta the others.
        double beta = 1.0 - (text / Math.Max(pixels, 1.0));
        var p = Engine.TensorClamp(score, NumOps.FromDouble(1e-6), NumOps.FromDouble(1 - 1e-6));
        var ones = CvTensorOps<T>.Fill(y.Shape.ToArray(), NumOps.One);
        var positive = Engine.TensorMultiplyScalar(Engine.TensorMultiply(y, Engine.TensorLog(p)), NumOps.FromDouble(beta));
        var negative = Engine.TensorMultiplyScalar(
            Engine.TensorMultiply(Engine.TensorSubtract(ones, y), Engine.TensorLog(Engine.TensorSubtract(ones, p))), NumOps.FromDouble(1 - beta));
        var entropy = Engine.TensorAdd(positive, negative);
        if (mask is not null) entropy = Engine.TensorMultiply(entropy, mask);
        return Engine.TensorMultiplyScalar(Engine.ReduceSum(entropy, null), NumOps.FromDouble(-1.0 / Math.Max(pixels, 1.0)));
    }

    private Tensor<T> RotatedBoxLoss(Tensor<T> geometry, Tensor<T> target, Tensor<T> y)
    {
        int batch = y.Shape[0], height = y.Shape[2], width = y.Shape[3];
        Tensor<T> Channel(Tensor<T> t, int c) => Engine.TensorSlice(t, new[] { 0, c, 0, 0 }, new[] { batch, 1, height, width });
        var p = Enumerable.Range(0, 5).Select(c => Channel(geometry, c)).ToArray();
        var t = Enumerable.Range(0, 5).Select(c => Channel(target, c)).ToArray();
        Tensor<T> Area(Tensor<T>[] d) => Engine.TensorMultiply(Engine.TensorAdd(d[0], d[2]), Engine.TensorAdd(d[1], d[3]));
        var intersection = Area(Enumerable.Range(0, 4).Select(c => Engine.TensorMin(p[c], t[c])).ToArray());
        var union = Engine.TensorSubtract(Engine.TensorAdd(Area(p), Area(t)), intersection);
        var overlap = Engine.TensorLog(Engine.TensorDivide(Engine.TensorAddScalar(intersection, NumOps.One), Engine.TensorAddScalar(union, NumOps.One)));
        var angle = Engine.TensorMultiplyScalar(
            Engine.TensorSubtract(CvTensorOps<T>.Fill(y.Shape.ToArray(), NumOps.One), Engine.TensorCos(Engine.TensorSubtract(p[4], t[4]))),
            NumOps.FromDouble(_settings.AngleWeight));
        return WeightedMean(Engine.TensorSubtract(angle, overlap), y);
    }

    private Tensor<T> QuadLoss(Tensor<T> geometry, Tensor<T> target, Tensor<T> y, Tensor<T> norm)
    {
        var difference = Engine.TensorAbs(Engine.TensorSubtract(geometry, target));
        var clipped = Engine.TensorMin(difference, CvTensorOps<T>.Fill(difference.Shape.ToArray(), NumOps.One));
        var smooth = Engine.TensorAdd(Engine.TensorMultiplyScalar(Engine.TensorSquare(clipped), NumOps.FromDouble(0.5)), Engine.TensorSubtract(difference, clipped));
        return WeightedMean(Engine.TensorMultiply(Engine.ReduceSum(smooth, new[] { 1 }, keepDims: true), norm), y);
    }

    /// <summary>
    /// The targets of one image at the pixels (4x, 4y) of the network's input:
    /// <list type="bullet">
    /// <item>The score is 1 inside each quadrilateral shrunk as in Sec. 3.3.1.</item>
    /// <item>For RBOX, a text pixel has its distances to the top, right, bottom and left edge of the quadrilateral's
    /// minimum-area rectangle and that rectangle's angle in [-pi/4, pi/4).</item>
    /// <item>For QUAD, it has the offsets to the four corners, from the one with the smallest x + y on.</item>
    /// </list>
    /// </summary>
    internal static (double[,] Score, double[][,] Geometry, double[,] Norm) BuildTargets(IReadOnlyList<TextPolygonTarget> polygons,
        int imageWidth, int imageHeight, int mapWidth, int mapHeight, bool rotatedBoxes, double shrinkRatio)
    {
        var score = new double[mapHeight, mapWidth];
        var norm = new double[mapHeight, mapWidth];
        var geometry = Enumerable.Range(0, rotatedBoxes ? 5 : 8).Select(_ => new double[mapHeight, mapWidth]).ToArray();
        foreach (var target in polygons)
        {
            var polygon = ToMap(target, imageWidth, imageHeight, mapWidth * Stride, mapHeight * Stride);
            if (TextTargetGeometry.Area(polygon) < 1.0) continue;
            var quad = polygon.Length == 4 ? polygon : TextTargetGeometry.MinAreaRectangle(polygon);
            double shortest = Enumerable.Range(0, 4).Min(i => Length(quad[i], quad[(i + 1) % 4]));
            if (shortest <= 0) continue;
            var shrunk = Shrink(quad, shrinkRatio);
            var rectangle = TextTargetGeometry.MinAreaRectangle(quad);
            var frame = RotatedBoxFrame(rectangle);
            double centerX = rectangle.Average(p => p.X), centerY = rectangle.Average(p => p.Y);
            int start = TopLeftVertex(quad);

            int x0 = Math.Max((int)Math.Ceiling(shrunk.Min(p => p.X) / Stride), 0), x1 = Math.Min((int)Math.Floor(shrunk.Max(p => p.X) / Stride), mapWidth - 1);
            int y0 = Math.Max((int)Math.Ceiling(shrunk.Min(p => p.Y) / Stride), 0), y1 = Math.Min((int)Math.Floor(shrunk.Max(p => p.Y) / Stride), mapHeight - 1);
            for (int row = y0; row <= y1; row++)
                for (int column = x0; column <= x1; column++)
                {
                    double x = column * Stride, y = row * Stride;
                    if (!TextTargetGeometry.Contains(shrunk, x, y)) continue;
                    score[row, column] = 1.0;
                    norm[row, column] = 1.0 / (8.0 * shortest);
                    var values = rotatedBoxes
                        ? RotatedBoxGeometry(x - centerX, y - centerY, frame)
                        : Enumerable.Range(0, 8).Select(i => i % 2 == 0 ? quad[(start + (i / 2)) % 4].X - x : quad[(start + (i / 2)) % 4].Y - y).ToArray();
                    for (int c = 0; c < values.Length; c++) geometry[c][row, column] = values[c];
                }
        }
        return (score, geometry, norm);
    }

    private static double Length((double X, double Y) a, (double X, double Y) b)
        => Math.Sqrt(((b.X - a.X) * (b.X - a.X)) + ((b.Y - a.Y) * (b.Y - a.Y)));

    /// <summary>
    /// The paper's shrinking (Sec. 3.3.1): every corner has the reference length r, its shorter adjacent edge. The two ends of an
    /// edge move toward each other by <paramref name="ratio"/> times their own r, first on the pair of opposite edges that is longer on
    /// average, then on the other pair.
    /// </summary>
    internal static (double X, double Y)[] Shrink(IReadOnlyList<(double X, double Y)> quad, double ratio)
    {
        var edges = Enumerable.Range(0, 4).Select(i => Length(quad[i], quad[(i + 1) % 4])).ToArray();
        var reach = Enumerable.Range(0, 4).Select(i => ratio * Math.Min(edges[i], edges[(i + 3) % 4])).ToArray();
        var result = quad.ToArray();
        int first = edges[0] + edges[2] > edges[1] + edges[3] ? 0 : 1;
        foreach (int edge in new[] { first, first + 2, 1 - first, 3 - first })
        {
            int a = edge % 4, b = (edge + 1) % 4;
            var (p, q) = (result[a], result[b]);
            double length = Length(p, q);
            if (length <= 0) continue;
            double ux = (q.X - p.X) / length, uy = (q.Y - p.Y) / length;
            result[a] = (p.X + (reach[a] * ux), p.Y + (reach[a] * uy));
            result[b] = (q.X - (reach[b] * ux), q.Y - (reach[b] * uy));
        }
        return result;
    }

    /// <summary>
    /// The rectangle's angle, width and height, with the angle folded into [-pi/4, pi/4) by swapping width and height on each
    /// quarter turn, so every rectangle has one description.
    /// </summary>
    private static (double Angle, double Width, double Height) RotatedBoxFrame(IReadOnlyList<(double X, double Y)> rectangle)
    {
        double angle = Math.Atan2(rectangle[1].Y - rectangle[0].Y, rectangle[1].X - rectangle[0].X);
        double width = Length(rectangle[0], rectangle[1]), height = Length(rectangle[0], rectangle[3]);
        while (angle >= Math.PI / 4) { angle -= Math.PI / 2; (width, height) = (height, width); }
        while (angle < -Math.PI / 4) { angle += Math.PI / 2; (width, height) = (height, width); }
        return (angle, width, height);
    }

    /// <summary>The distances to the top, right, bottom and left edge and the angle, at an offset from the rectangle's center.</summary>
    private static double[] RotatedBoxGeometry(double dx, double dy, (double Angle, double Width, double Height) frame)
    {
        double cos = Math.Cos(frame.Angle), sin = Math.Sin(frame.Angle), u = (dx * cos) + (dy * sin), v = (dy * cos) - (dx * sin);
        return new[] { (frame.Height / 2) + v, (frame.Width / 2) - u, (frame.Height / 2) - v, (frame.Width / 2) + u, frame.Angle };
    }

    /// <summary>The index of the corner with the smallest x + y, where the paper's QUAD target starts.</summary>
    private static int TopLeftVertex(IReadOnlyList<(double X, double Y)> quad)
    {
        int start = 0;
        for (int i = 1; i < 4; i++)
            if (quad[i].X + quad[i].Y < quad[start].X + quad[start].Y) start = i;
        return start;
    }

    /// <inheritdoc/>
    protected override long GetHeadParameterCount()
        => NormalizedConvolutions.Sum(part => part.Conv.GetParameterCount() + part.Norm.GetParameterCount())
           + _scoreHead.GetParameterCount() + _geometryHead.GetParameterCount();

    /// <inheritdoc/>
    /// <remarks>
    /// Reads this library's own files and the VGG16-BN checkpoint of SakuraRiven/EAST (<c>east_vgg16.pth</c>), given as a path or an
    /// address.
    /// </remarks>
    public override async Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default)
    {
        string path = await DetectorCheckpoint.ResolveFileAsync(new WeightDownloader(), pathOrUrl, cancellationToken).ConfigureAwait(false);
        if (DetectorCheckpoint.IsTorch(path))
        {
            DetectorCheckpoint.Load(path, Name, "merge.conv1.weight", LoadTorchWeights,
                name => name.EndsWith("num_batches_tracked", StringComparison.Ordinal));
            return;
        }

        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream);
        if (reader.ReadInt32() != WeightFileMagic) throw new InvalidDataException("This is not an EAST weight file: its first bytes are different.");
        int version = reader.ReadInt32();
        if (version != WeightFileVersion)
            throw DetectorCheckpoint.UnsupportedVersion("EAST", version, WeightFileVersion, (1, "0.235.0 or earlier"), (2, "0.236.0 or later"));
        string shape = reader.ReadString();
        if (shape != WeightFileShape)
            throw new InvalidDataException($"The weight file holds an EAST with {shape}, but this model has {WeightFileShape}.");
        RestartWeightAveraging();
        EnsureDeferredShapesResolved();
        EnsureBackbone.ReadParameters(reader);
        foreach (var (conv, norm) in NormalizedConvolutions)
        {
            conv.ReadParameters(reader);
            norm.ReadParameters(reader);
        }
        _scoreHead.ReadParameters(reader);
        _geometryHead.ReadParameters(reader);
    }

    // Everything that decides the shape or the meaning of the weights.
    private string WeightFileShape => FormattableString.Invariant(
        $"{(_settings.ResNet is { } variant ? $"{variant}" : _settings.BatchNormalization ? "VGG16-BN" : "VGG16")}, {(_settings.RotatedBoxes ? $"rotated boxes up to {_settings.MaximumDistance} pixels" : "quadrilaterals")}");

    /// <inheritdoc/>
    public override void SaveWeights(string path)
    {
        EnsureDeferredShapesResolved();
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);
        writer.Write(WeightFileMagic);
        writer.Write(WeightFileVersion);
        writer.Write(WeightFileShape);
        EnsureBackbone.WriteParameters(writer);
        foreach (var (conv, norm) in NormalizedConvolutions)
        {
            conv.WriteParameters(writer);
            norm.WriteParameters(writer);
        }
        _scoreHead.WriteParameters(writer);
        _geometryHead.WriteParameters(writer);
    }

    /// <summary>
    /// Loads a state dict of SakuraRiven/EAST. It has the distances and the angle in two layers, the distances in the order top,
    /// bottom, left, right, and an angle that turns the rectangle back, which is this model's with the opposite sign:
    /// <c>sigmoid(-x) - 0.5 = -(sigmoid(x) - 0.5)</c>.
    /// </summary>
    internal void LoadTorchWeights(ModelLoading.TorchTensorSource source)
    {
        if (EnsureBackbone is not VGG16Backbone<T> vgg || !_settings.BatchNormalization || !_settings.RotatedBoxes)
            throw new InvalidOperationException($"The published weights are for VGG16-BN with rotated boxes, and this EAST has {WeightFileShape}.");
        RestartWeightAveraging();
        EnsureDeferredShapesResolved();
        vgg.LoadTorchWeights(source.WithPrefix("extractor."));
        var convolutions = NormalizedConvolutions;
        for (int i = 0; i < convolutions.Length; i++)
        {
            var (conv, norm) = convolutions[i];
            TorchParameters.Conv2d(conv.Layer, source, $"merge.conv{i + 1}.weight", conv.Layer.GetFilters().Shape.ToArray(), $"merge.conv{i + 1}.bias");
            TorchParameters.BatchNorm(norm.Layer, source, $"merge.bn{i + 1}.", conv.Layer.GetFilters().Shape[0]);
        }
        TorchParameters.Conv2d(_scoreHead.Layer, source, "output.conv1.weight", new[] { 1, FinalChannels, 1, 1 }, "output.conv1.bias");
        double[] distances = source.Read("output.conv2.weight", new[] { 4, FinalChannels, 1, 1 }), distanceBiases = source.Read("output.conv2.bias", new[] { 4 });
        double[] angle = source.Read("output.conv3.weight", new[] { 1, FinalChannels, 1, 1 }), angleBias = source.Read("output.conv3.bias", new[] { 1 });
        var order = new[] { 0, 3, 1, 2 }; // top, right, bottom, left
        var weights = order.SelectMany(i => distances.Skip(i * FinalChannels).Take(FinalChannels)).Concat(angle.Select(v => -v)).ToArray();
        var biases = order.Select(i => distanceBiases[i]).Concat(angleBias.Select(v => -v)).ToArray();
        TorchParameters.Conv2d(_geometryHead.Layer, ModelLoading.TorchTensorSource.From((name, _) => name == "weight" ? weights : biases),
            "weight", new[] { GeometryChannels, FinalChannels, 1, 1 }, "bias");
    }
}
