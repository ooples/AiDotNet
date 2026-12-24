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
/// DBNet (Differentiable Binarization) text detector.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> DBNet finds the words in a photograph, bent ones too. For every pixel it says how likely it lies in
/// the core of a word; each connected core is then grown back to the size of its word. While training it also learns, for every
/// pixel, the threshold that separates neighbouring words best.</para>
/// <para>
/// The network is the paper's without deformable convolutions: a ResNet, a feature pyramid whose four levels are merged at a
/// quarter of the image's size, and two equal heads that bring the probability map and the threshold map to its full size. The
/// authors' code has no licence and was not used; what the paper leaves open follows the independent implementation in
/// MMOCR (Apache-2.0), against which this one is verified and whose DBNet weights
/// <see cref="LoadWeightsAsync"/> reads. <see cref="DBNetOptions{T}"/> has every setting.
/// </para>
/// <para>Reference: Liao et al., "Real-time Scene Text Detection with Differentiable Binarization", AAAI 2020</para>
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
    private const int WeightFileMagic = 0x44424E54; // "DBNT" in ASCII
    private const int WeightFileVersion = 3;

    /// <summary>The coarsest feature map's stride, which both sides of the network's input are a multiple of.</summary>
    private const int CoarsestStride = 32;

    /// <summary>Keeps the losses' denominators above 0.</summary>
    private const double Epsilon = 1e-6;

    private readonly DbFeaturePyramid<T> _pyramid;
    private readonly DbHead<T> _probabilityHead;
    private readonly DbHead<T> _thresholdHead;

    [Scratch]
    private readonly DBNetSettings _settings;

    /// <inheritdoc/>
    public override string Name => "DBNet";

    /// <summary>Creates a DBNet with random weights.</summary>
    /// <param name="options">The options; <see cref="DBNetOptions{T}"/> has DBNet's own settings.</param>
    /// <exception cref="ArgumentException">A setting is out of range, or two do not fit together.</exception>
    public DBNet(TextDetectionOptions<T> options) : base(options)
    {
        _settings = DBNetSettings.Create(options);
        Backbone = new ResNet<T>(options: new ResNetBackboneOptions { Variant = _settings.ResNet });
        var random = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();
        _pyramid = new DbFeaturePyramid<T>(Backbone.OutputChannels, _settings.Channels, random);
        _probabilityHead = new DbHead<T>(_settings.Channels, random);
        _thresholdHead = new DbHead<T>(_settings.Channels, random);
        SetTrainingMode(false);
    }

    private protected override double PublishedConfidenceThreshold => 0.3;

    /// <inheritdoc/>
    public override void SetTrainingMode(bool training)
    {
        base.SetTrainingMode(training);
        _probabilityHead?.SetTrainingMode(training);
        _thresholdHead?.SetTrainingMode(training);
    }

    private DetectionImageTransform Transform(int imageHeight, int imageWidth)
    {
        if (ConfiguredInputSize() is not { } size)
            return DetectionImageTransform.Create(ImageResizeMode.ShortestEdge, imageHeight, imageWidth, _settings.ShortestSide, _settings.LongestSide,
                PixelInterpolation.OpenCv);
        if (size.Height % CoarsestStride != 0 || size.Width % CoarsestStride != 0)
            throw new ArgumentException($"DBNet needs an InputSize of multiples of {CoarsestStride}; got {size.Height}x{size.Width}.", nameof(Options.InputSize));
        return DetectionImageTransform.Create(ImageResizeMode.Stretch, imageHeight, imageWidth, size.Height, size.Width, PixelInterpolation.OpenCv);
    }

    private protected override (int Height, int Width) NetworkSize(int imageHeight, int imageWidth)
    {
        var transform = Transform(imageHeight, imageWidth);
        return (transform.ResizedHeight + transform.Bottom, transform.ResizedWidth + transform.Right);
    }

    /// <inheritdoc/>
    /// <remarks>The parameters do not depend on the image's size, so the smallest one serves.</remarks>
    protected override int[] DeferredParameterProbeShape => new[] { 1, 3, CoarsestStride, CoarsestStride };

    /// <summary>
    /// Resizes the images (0 to 255) as OpenCV does, subtracts the mean, divides by the standard deviation and adds zeros at the
    /// bottom and the right up to multiples of 32.
    /// </summary>
    protected override Tensor<T> Preprocess(Tensor<T> image)
    {
        if (image.Shape[image.Rank - 3] != 3)
            throw new ArgumentException($"DBNet takes images with three channels; got {image.Shape[image.Rank - 3]}.", nameof(image));
        var transform = Transform(image.Shape[image.Rank - 2], image.Shape[image.Rank - 1]);
        var batched = image.Rank == 3 ? Engine.Reshape(image, new[] { 1, image.Shape[0], image.Shape[1], image.Shape[2] }) : image;
        var prepared = transform.Pad(CvTensorOps<T>.NormalizeChannels(transform.Resize(batched), _settings.Mean, _settings.Deviation), 0.0);
        NoteResolvedInput(prepared);
        return prepared;
    }

    private Tensor<T> Fuse(Tensor<T> input) => _pyramid.Forward(EnsureBackbone.ExtractFeatures(input));

    /// <inheritdoc/>
    /// <remarks>The probability map, the threshold map and the binary map, each of the input's size.</remarks>
    protected override List<Tensor<T>> Forward(Tensor<T> input) => ForwardForLoss(input).Take(3).ToList();

    /// <summary>The three maps, and the probability map before the sigmoid, which the cross-entropy reads.</summary>
    private protected override List<Tensor<T>> ForwardForLoss(Tensor<T> input)
    {
        var fused = Fuse(input);
        var logits = _probabilityHead.Forward(fused);
        var probability = Engine.Sigmoid(logits);
        var threshold = Engine.Sigmoid(_thresholdHead.Forward(fused));
        return new List<Tensor<T>> { probability, threshold, ApplyDifferentiableBinarization(probability, threshold, _settings.Factor), logits };
    }

    /// <summary>The probability map alone: the threshold map only serves training.</summary>
    private protected override List<Tensor<T>> ForwardForDetection(Tensor<T> input)
        => new() { Engine.Sigmoid(_probabilityHead.Forward(Fuse(input))) };

    /// <summary>The paper's approximate binary map, <c>1 / (1 + exp(-k (P - T)))</c> (Eq. 2).</summary>
    internal static Tensor<T> ApplyDifferentiableBinarization(Tensor<T> prob, Tensor<T> thresh, double k)
    {
        var engine = AiDotNetEngine.Current;
        return engine.Sigmoid(engine.TensorMultiplyScalar(engine.TensorSubtract(prob, thresh), MathHelper.GetNumericOperations<T>().FromDouble(k)));
    }

    /// <summary>The paper's optimizer (Sec. 4.2): SGD with momentum, weight decay and a polynomial decay of the learning rate.</summary>
    protected override AiDotNet.Interfaces.IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateTrainingOptimizer()
        => new ReferenceSgdOptimizer<T>(this, _settings.LearningRate, _settings.Momentum, _settings.WeightDecay,
            new AiDotNet.LearningRateSchedulers.PolynomialLRScheduler(_settings.LearningRate, _settings.DecaySteps, _settings.DecayPower,
                _settings.MinimumLearningRate));

    /// <summary>The loss a training step minimizes, without taking the step.</summary>
    internal Tensor<T> TrainingLoss(Tensor<T> images, TextDetectionTrainingBatch targets, int imageWidth, int imageHeight)
        => TextDetectionLoss(ForwardForLoss(Preprocess(images)), targets, imageWidth, imageHeight);

    /// <summary>
    /// The paper's loss (Sec. 3.4), the weighted sum of
    /// <list type="bullet">
    /// <item>the cross-entropy of the probability map against the shrunk texts, over their pixels and the hardest others,</item>
    /// <item>the L1 distance of the threshold map from its target around the texts' borders,</item>
    /// <item>one minus the Dice coefficient of the binary map and the shrunk texts.</item>
    /// </list>
    /// </summary>
    protected override Tensor<T> TextDetectionLoss(List<Tensor<T>> outputs, TextDetectionTrainingBatch targets, int imageWidth, int imageHeight)
    {
        var logits = outputs[3];
        int batch = logits.Shape[0], mapHeight = logits.Shape[2], mapWidth = logits.Shape[3];
        var transform = Transform(imageHeight, imageWidth);
        double scaleX = (double)transform.ResizedWidth / imageWidth, scaleY = (double)transform.ResizedHeight / imageHeight;
        var maps = Enumerable.Range(0, batch).Select(b => BuildTargets(
            targets[b].Select(text => TextTargetGeometry.Scale(text.Points, scaleX, scaleY)).ToList(), mapWidth, mapHeight, _settings,
            targets[b].Select(text => text.Ignore).ToList())).ToArray();
        var kernel = MapTensor(maps.Select(m => new[] { m.Kernel }).ToList());
        var mask = MapTensor(maps.Select(m => new[] { m.Mask }).ToList());
        var border = MapTensor(maps.Select(m => new[] { m.Border }).ToList());
        var borderMask = MapTensor(maps.Select(m => new[] { m.BorderMask }).ToList());

        var entropy = Engine.TensorSubtract(Engine.Softplus(logits), Engine.TensorMultiply(logits, kernel));
        var probabilityLoss = MaskedMean(entropy, HardNegativeWeights(entropy, kernel, mask, _settings.NegativeRatio));
        var thresholdLoss = MaskedMean(Engine.TensorAbs(Engine.TensorSubtract(outputs[1], border)), borderMask);
        // One shape for the three terms, because a reduction returns rank 0 or [1] depending on its path.
        Tensor<T> Weighted(Tensor<T> loss, double weight) => Engine.TensorMultiplyScalar(Engine.Reshape(loss, new[] { 1 }), NumOps.FromDouble(weight));
        return Engine.TensorAdd(
            Engine.TensorAdd(Weighted(probabilityLoss, _settings.ProbabilityWeight), Weighted(thresholdLoss, _settings.ThresholdWeight)),
            Weighted(DiceLoss(outputs[2], kernel, mask), _settings.BinaryWeight));
    }

    private Tensor<T> MaskedMean(Tensor<T> values, Tensor<T> weights)
        => Engine.TensorDivide(Engine.ReduceSum(Engine.TensorMultiply(values, weights), null),
            Engine.TensorAddScalar(Engine.ReduceSum(weights, null), NumOps.FromDouble(Epsilon)));

    /// <summary>
    /// The targets of one image, whose texts are given in pixels of the maps:
    /// <list type="bullet">
    /// <item>The kernel is 1 inside each text shrunk by <c>area * (1 - r^2) / perimeter</c>, rounded to whole pixels.</item>
    /// <item>The mask is 0 on texts that are to be ignored or too small, or of which the shrinking leaves nothing or several parts.</item>
    /// <item>The border falls from the maximum threshold on a text's border to the minimum at that distance from it.</item>
    /// <item>The border's mask is 1 inside the texts grown by that distance.</item>
    /// </list>
    /// </summary>
    internal static (double[,] Kernel, double[,] Mask, double[,] Border, double[,] BorderMask) BuildTargets(
        IReadOnlyList<(double X, double Y)[]> polygons, int mapWidth, int mapHeight, DBNetSettings settings,
        IReadOnlyList<bool>? ignored = null)
    {
        var kernel = new double[mapHeight, mapWidth];
        var mask = new double[mapHeight, mapWidth];
        var closeness = new double[mapHeight, mapWidth];
        var borderMask = new double[mapHeight, mapWidth];
        for (int y = 0; y < mapHeight; y++) for (int x = 0; x < mapWidth; x++) mask[y, x] = 1.0;
        void Fill(double[,] map, IReadOnlyList<(int X, int Y)> polygon, double value)
        {
            var filled = TextContourGeometry.Fill(polygon, 0, 0, mapWidth, mapHeight);
            for (int i = 0; i < filled.Length; i++) if (filled[i]) map[i / mapWidth, i % mapWidth] = value;
        }

        double kept = 1 - (settings.ShrinkRatio * settings.ShrinkRatio);
        for (int index = 0; index < polygons.Count; index++)
        {
            var polygon = polygons[index];
            var pixels = polygon.Select(p => ((int)p.X, (int)p.Y)).ToArray();
            double shrinking = Math.Floor((TextContourGeometry.Area(pixels) * kept / (TextContourGeometry.Perimeter(pixels) + 0.001)) + 0.5);
            var shrunk = ignored?[index] != true && IsLargeEnough(polygon, settings.MinimumTextSize) ? TextContourGeometry.Outline(pixels, -shrinking) : null;
            if (shrunk is null)
            {
                Fill(mask, pixels, 0.0);
                continue;
            }
            Fill(kernel, shrunk, 1.0);

            double distance = TextTargetGeometry.ShrinkDistance(polygon, settings.ShrinkRatio);
            var grown = TextContourGeometry.Outline(pixels, distance) ?? pixels.ToList();
            Fill(borderMask, grown, 1.0);
            int x1 = Math.Min(grown.Max(p => p.X), mapWidth - 1), y1 = Math.Min(grown.Max(p => p.Y), mapHeight - 1);
            for (int y = Math.Max(grown.Min(p => p.Y), 0); y <= y1; y++)
                for (int x = Math.Max(grown.Min(p => p.X), 0); x <= x1; x++)
                {
                    double nearest = Enumerable.Range(0, polygon.Length).Min(i => EdgeDistance(x, y, polygon[i], polygon[(i + 1) % polygon.Length]));
                    closeness[y, x] = Math.Max(closeness[y, x], 1.0 - Math.Min(nearest / distance, 1.0));
                }
        }

        var border = new double[mapHeight, mapWidth];
        for (int y = 0; y < mapHeight; y++)
            for (int x = 0; x < mapWidth; x++)
                border[y, x] = (closeness[y, x] * (settings.MaximumThreshold - settings.MinimumThreshold)) + settings.MinimumThreshold;
        return (kernel, mask, border, borderMask);
    }

    private static bool IsLargeEnough((double X, double Y)[] polygon, double minimumSide)
        => TextTargetGeometry.Area(polygon) >= 1.0 && ShorterSide(TextTargetGeometry.MinAreaRectangle(polygon)) >= minimumSide;

    private static double ShorterSide(IReadOnlyList<(double X, double Y)> rectangle)
        => Math.Sqrt(Math.Min(SquaredDistance(rectangle[0], rectangle[1]), SquaredDistance(rectangle[1], rectangle[2])));

    private static double SquaredDistance((double X, double Y) a, (double X, double Y) b) => ((b.X - a.X) * (b.X - a.X)) + ((b.Y - a.Y) * (b.Y - a.Y));

    /// <summary>
    /// The distance from a pixel to an edge as the published training measures it: to the edge's line for a pixel within the circle
    /// that has the edge as its diameter, for any other to the nearer end.
    /// </summary>
    private static double EdgeDistance(double x, double y, (double X, double Y) a, (double X, double Y) b)
    {
        double toA = SquaredDistance((x, y), a), toB = SquaredDistance((x, y), b), length = SquaredDistance(a, b);
        if (length - toA - toB < 0) return Math.Sqrt(Math.Min(toA, toB));
        return length > 0 ? Math.Abs(((b.X - a.X) * (a.Y - y)) - ((a.X - x) * (b.Y - a.Y))) / Math.Sqrt(length) : 0.0;
    }

    /// <summary>
    /// 1 for every text pixel and, of the others, for the <paramref name="ratio"/> times as many with the largest loss; 0 for the
    /// rest and where the mask is 0. The selection itself has no gradient.
    /// </summary>
    private static Tensor<T> HardNegativeWeights(Tensor<T> loss, Tensor<T> kernel, Tensor<T> mask, double ratio)
        => AiDotNet.Training.CompiledStepHostValue<T>.Compute("DBNetHardNegativeWeights", new[] { loss, kernel, mask }, loss.Shape.ToArray(),
            (inputs, output) =>
            {
                double[] losses = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(inputs[0].ToArray());
                double[] text = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(inputs[1].ToArray());
                double[] counted = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(inputs[2].ToArray());
                var weights = new double[losses.Length];
                var negatives = new List<double>();
                int positives = 0;
                for (int i = 0; i < losses.Length; i++)
                {
                    if (counted[i] < 0.5) continue;
                    if (text[i] < 0.5) negatives.Add(losses[i]);
                    else (weights[i], positives) = (1.0, positives + 1);
                }

                int keep = (int)Math.Min(negatives.Count, positives * ratio);
                if (keep > 0)
                {
                    // Every loss above the smallest one kept counts, and as many equal to it as there is room for.
                    double smallest = HardNegativeSelection.KthLargest(negatives.ToArray(), keep);
                    int equal = keep - negatives.Count(value => value > smallest);
                    for (int i = 0; i < losses.Length; i++)
                        if (counted[i] >= 0.5 && text[i] < 0.5 && (losses[i] > smallest || (losses[i] == smallest && equal-- > 0))) weights[i] = 1.0;
                }
                AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(weights, output.AsWritableSpan());
            });

    /// <inheritdoc/>
    /// <remarks>
    /// Each border of the thresholded probability map, simplified, is a candidate with the mean probability inside it as its
    /// confidence. It is grown back to the whole text and reported as the smallest rectangle around it or as a polygon. Regions are
    /// not suppressed by one another, as no two borders of a map cross. They come back in the order of their confidence.
    /// </remarks>
    protected override List<TextRegion<T>> PostProcess(List<Tensor<T>> outputs, int imageWidth, int imageHeight, double confidenceThreshold)
    {
        int height = outputs[0].Shape[2], width = outputs[0].Shape[3];
        double[] probability = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(outputs[0].ToArray());
        var transform = Transform(imageHeight, imageWidth);
        double scaleX = (double)imageWidth / transform.ResizedWidth, scaleY = (double)imageHeight / transform.ResizedHeight;

        var regions = new List<(double Score, TextRegion<T> Region)>();
        foreach (var contour in TextContourGeometry.Contours(probability.Select(p => p > _settings.MapThreshold).ToArray(), height, width))
        {
            var border = TextContourGeometry.Simplify(contour, _settings.Tolerance * TextContourGeometry.Perimeter(contour));
            if (border.Count < 4) continue;
            double score = MeanInside(probability, width, border);
            if (score < confidenceThreshold) continue;
            var grown = TextContourGeometry.Outline(border, TextContourGeometry.Area(border) * _settings.UnclipRatio / TextContourGeometry.Perimeter(border));
            if (grown is null) continue;

            var polygon = grown.Select(p => ((double)p.X, (double)p.Y)).ToArray();
            var rectangle = TextTargetGeometry.MinAreaRectangle(polygon);
            if (rectangle.Length != 4 || (_settings.Polygons ? polygon.Length < 4 : ShorterSide(rectangle) < _settings.MinimumTextWidth)) continue;
            var region = TextRegion<T>.FromPolygon(
                (_settings.Polygons ? polygon : rectangle).Select(p => (NumOps.FromDouble(p.Item1 * scaleX), NumOps.FromDouble(p.Item2 * scaleY))).ToList(),
                NumOps.FromDouble(score));
            region.RegionType = TextRegionType.Word;
            region.RotationAngle = Math.Atan2((rectangle[1].Y - rectangle[0].Y) * scaleY, (rectangle[1].X - rectangle[0].X) * scaleX) * 180.0 / Math.PI;
            regions.Add((score, region));
        }
        return regions.OrderByDescending(r => r.Score).Take(Options.MaxDetections).Select(r => r.Region).ToList();
    }

    private static double MeanInside(double[] map, int mapWidth, List<(int X, int Y)> polygon)
    {
        int left = polygon.Min(p => p.X), top = polygon.Min(p => p.Y);
        int width = polygon.Max(p => p.X) - left + 1, height = polygon.Max(p => p.Y) - top + 1;
        var filled = TextContourGeometry.Fill(polygon, left, top, width, height);
        double sum = 0;
        int count = 0;
        for (int i = 0; i < filled.Length; i++)
            if (filled[i]) (sum, count) = (sum + map[((top + (i / width)) * mapWidth) + left + (i % width)], count + 1);
        return sum / count;
    }

    /// <inheritdoc/>
    protected override long GetHeadParameterCount() => _pyramid.ParameterCount + _probabilityHead.ParameterCount + _thresholdHead.ParameterCount;

    /// <inheritdoc/>
    /// <remarks>
    /// Reads this library's own files and MMOCR's DBNet checkpoints for a ResNet without deformable convolutions, given as a path or
    /// an address.
    /// </remarks>
    public override async Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default)
    {
        string path = await DetectorCheckpoint.ResolveFileAsync(new WeightDownloader(), pathOrUrl, cancellationToken).ConfigureAwait(false);
        if (DetectorCheckpoint.IsTorch(path))
        {
            DetectorCheckpoint.Load(path, Name, "neck.lateral_convs.0.conv.weight", LoadTorchWeights,
                name => name.EndsWith("num_batches_tracked", StringComparison.Ordinal) || name.StartsWith("data_preprocessor.", StringComparison.Ordinal));
            return;
        }

        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream);
        if (reader.ReadInt32() != WeightFileMagic) throw new InvalidDataException("This is not a DBNet weight file: its first bytes are different.");
        int version = reader.ReadInt32();
        if (version != WeightFileVersion)
            throw DetectorCheckpoint.UnsupportedVersion(Name, version, WeightFileVersion, (1, "0.232.0 or earlier"), (2, "0.233.0 or later"));
        string shape = reader.ReadString();
        if (shape != WeightFileShape)
            throw new InvalidDataException($"The weight file holds a DBNet with {shape}, but this model has {WeightFileShape}.");
        RestartWeightAveraging();
        EnsureDeferredShapesResolved();
        EnsureBackbone.ReadParameters(reader);
        _pyramid.ReadParameters(reader);
        _probabilityHead.ReadParameters(reader);
        _thresholdHead.ReadParameters(reader);
    }

    // Everything that decides the shape of the weights.
    private string WeightFileShape => FormattableString.Invariant($"{_settings.ResNet} and {_settings.Channels} pyramid channels");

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
        _pyramid.WriteParameters(writer);
        _probabilityHead.WriteParameters(writer);
        _thresholdHead.WriteParameters(writer);
    }

    /// <summary>Loads a state dict of MMOCR's DBNet.</summary>
    internal void LoadTorchWeights(ModelLoading.TorchTensorSource source)
    {
        RestartWeightAveraging();
        EnsureDeferredShapesResolved();
        ((ResNet<T>)EnsureBackbone).LoadTorchWeights(source.WithPrefix("backbone."));
        _pyramid.LoadTorchWeights(source.WithPrefix("neck."));
        _probabilityHead.LoadTorchWeights(source.WithPrefix("det_head.binarize."));
        _thresholdHead.LoadTorchWeights(source.WithPrefix("det_head.threshold."));
    }
}

/// <summary>
/// DBNet's feature pyramid: 1x1 convolutions bring the backbone's levels to one width, each level adds the coarser one, 3x3
/// convolutions reduce each to a quarter of the width, and all are concatenated at the finest level's size, the finest first.
/// </summary>
internal sealed class DbFeaturePyramid<T> : CvParameterModule<T>
{
    private readonly Conv2D<T>[] _lateral;
    private readonly Conv2D<T>[] _smooth;

    public DbFeaturePyramid(IReadOnlyList<int> stageChannels, int width, Random random)
    {
        // Kaiming's normal rule over the outputs.
        Conv2D<T> Convolution(int inputs, int outputs, int kernel)
        {
            var conv = new Conv2D<T>(inputs, outputs, kernel, padding: kernel / 2, bias: false);
            CvTensorOps<T>.FillNormal(conv.Layer.GetFilters(), random, Math.Sqrt(2.0 / ((double)outputs * kernel * kernel)));
            return conv;
        }

        _lateral = stageChannels.Select(channels => Convolution(channels, width, 1)).ToArray();
        _smooth = stageChannels.Select(_ => Convolution(width, width / 4, 3)).ToArray();
    }

    public Tensor<T> Forward(List<Tensor<T>> features)
    {
        var merged = features.Select((feature, i) => _lateral[i].Forward(feature)).ToArray();
        for (int i = merged.Length - 2; i >= 0; i--)
            merged[i] = AiDotNetEngine.Current.TensorAdd(merged[i], CvTensorOps<T>.ResizeNearest(merged[i + 1], merged[i].Shape[2], merged[i].Shape[3]));
        int height = merged[0].Shape[2], width = merged[0].Shape[3];
        var levels = merged.Select((level, i) => i == 0 ? _smooth[i].Forward(level) : CvTensorOps<T>.ResizeNearest(_smooth[i].Forward(level), height, width));
        return AiDotNetEngine.Current.TensorConcatenate(levels.ToArray(), 1);
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren() => _lateral.Concat(_smooth);

    public void WriteParameters(BinaryWriter writer)
    {
        foreach (var conv in _lateral.Concat(_smooth)) conv.WriteParameters(writer);
    }

    public void ReadParameters(BinaryReader reader)
    {
        foreach (var conv in _lateral.Concat(_smooth)) conv.ReadParameters(reader);
    }

    public void LoadTorchWeights(ModelLoading.TorchTensorSource source)
    {
        foreach (var (name, convs) in new[] { ("lateral_convs", _lateral), ("smooth_convs", _smooth) })
            for (int i = 0; i < convs.Length; i++)
                TorchParameters.Conv2d(convs[i].Layer, source, $"{name}.{i}.conv.weight", convs[i].Layer.GetFilters().Shape.ToArray(), null);
    }
}

/// <summary>
/// One head of DBNet, up to its sigmoid: a 3x3 convolution to a quarter of the width and two transposed convolutions that each
/// double the size, with batch normalization and ReLU after the first two.
/// </summary>
internal sealed class DbHead<T> : CvParameterModule<T>
{
    private readonly Conv2D<T> _conv;
    private readonly BatchNorm2D<T> _norm1;
    private readonly ConvTranspose2D<T> _up1;
    private readonly BatchNorm2D<T> _norm2;
    private readonly ConvTranspose2D<T> _up2;

    public DbHead(int width, Random random)
    {
        int inner = width / 4;
        _conv = new Conv2D<T>(width, inner, kernelSize: 3, padding: 1, bias: false);
        _norm1 = new BatchNorm2D<T>(inner);
        _up1 = new ConvTranspose2D<T>(inner, inner, kernelSize: 2, stride: 2, random);
        _norm2 = new BatchNorm2D<T>(inner);
        _up2 = new ConvTranspose2D<T>(inner, 1, kernelSize: 2, stride: 2, random);
    }

    public Tensor<T> Forward(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var h = engine.ReLU(_norm1.Forward(_conv.Forward(x)));
        return _up2.Forward(engine.ReLU(_norm2.Forward(_up1.Forward(h))));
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

    /// <summary>Loads the <c>nn.Sequential</c> the published heads are: the numbers are its positions.</summary>
    public void LoadTorchWeights(ModelLoading.TorchTensorSource source)
    {
        var filters = _conv.Layer.GetFilters().Shape.ToArray();
        TorchParameters.Conv2d(_conv.Layer, source, "0.weight", filters, null);
        TorchParameters.BatchNorm(_norm1.Layer, source, "1.", filters[0]);
        YoloTorchWeights.ConvTranspose2d(source, _up1.Layer, "3");
        TorchParameters.BatchNorm(_norm2.Layer, source, "4.", filters[0]);
        YoloTorchWeights.ConvTranspose2d(source, _up2.Layer, "6");
    }
}
