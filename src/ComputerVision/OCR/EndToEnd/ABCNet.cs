using System.IO;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.Necks;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;
using AiDotNet.ComputerVision.Detection.PostProcessing;
using AiDotNet.ComputerVision.Detection.TextDetection;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.Enums;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.OCR.EndToEnd;

/// <summary>
/// ABCNet: finds text of any shape, bent text too, and reads it, both in one pass.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> ABCNet describes the upper and the lower border of a word with one smooth curve each. It samples what it
/// saw of the image along these curves, which straightens the word, and reads the straightened word letter by letter.
/// <see cref="TextRegion{T}.Text"/> of each region <c>Detect</c> gives holds what it read, and
/// <see cref="TextRegion{T}.ControlPoints"/> the curves.</para>
/// <para>
/// The network is written from the paper alone: a ResNet with a feature pyramid; an anchor-free detector in the manner of FCOS with
/// 16 more outputs for the control points of the two curves; BezierAlign on the maps at a quarter, an eighth and a sixteenth of the
/// image's size; and a recognizer of six convolutions, a bidirectional LSTM and a linear layer, trained with CTC. In training the
/// recognizer reads along the annotated curves, in use along the found ones.
/// </para>
/// <para>
/// Left open by the paper, and decided here:
/// <list type="bullet">
/// <item>The detector's towers, losses, matching rule and thresholds are those of torchvision's FCOS, on the cell centres of the FCOS
/// paper.</item>
/// <item>The control points are relative to the upper left corner of the whole text's upright box, in strides of the location's level, and
/// learn with a smooth L1 loss.</item>
/// <item>A text is read from the level the feature pyramid paper assigns its box to, within the three the paper names, and sampled at the
/// centres of the output's cells, as RoIAlign does.</item>
/// <item>The recognizer's convolutions are followed by ReLU alone.</item>
/// </list>
/// The authors' code may not be used commercially and was neither read nor used, and its weights cannot be loaded.
/// <see cref="ABCNetOptions{T}"/> has every setting.
/// </para>
/// <para>Reference: Liu et al., "ABCNet: Real-time Scene Text Spotting with Adaptive Bezier-Curve Network", CVPR 2020</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Detection)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("ABCNet: Real-time Scene Text Spotting with Adaptive Bezier-Curve Network",
    "https://arxiv.org/abs/2002.10200",
    Year = 2020,
    Authors = "Yuliang Liu, Hao Chen, Chunhua Shen, Tong He, Lianwen Jin, Liangwei Wang")]
public partial class ABCNet<T> : TextDetectorBase<T>
{
    private const int WeightFileMagic = 0x4142434E; // "ABCN" in ASCII
    private const int WeightFileVersion = 1;

    /// <summary>The backbone's coarsest stride, which both sides of the network's input are a multiple of.</summary>
    private const int CoarsestStride = 32;

    /// <summary>The strides of the levels the recognizer reads from.</summary>
    private static readonly int[] ReadingStrides = { 4, 8, 16 };

    /// <summary>The four outputs of the detector, before the maps the recognizer reads from.</summary>
    private const int DetectionOutputs = 4;

    private readonly FPN<T> _pyramid;
    private readonly AbcDetector<T> _detector;
    private readonly AbcRecognizer<T> _recognizer;

    [Scratch]
    private readonly ABCNetSettings _settings;

    /// <inheritdoc/>
    public override string Name => "ABCNet";

    /// <summary>Creates an ABCNet with random weights.</summary>
    /// <param name="options">The options; <see cref="ABCNetOptions{T}"/> has ABCNet's own settings.</param>
    /// <exception cref="ArgumentException">A setting is out of range, or two do not fit together.</exception>
    public ABCNet(TextDetectionOptions<T> options) : base(options)
    {
        _settings = ABCNetSettings.Create(options);
        Backbone = new ResNet<T>(options: new ResNetBackboneOptions { Variant = _settings.ResNet });
        _pyramid = new FPN<T>(Backbone.OutputChannels.ToArray(), _settings.Channels, weightGain: 3.0);
        var random = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();
        _detector = new AbcDetector<T>(_settings.Channels, random);
        _recognizer = new AbcRecognizer<T>(_settings.Channels, _settings.Hidden, _settings.Classes, random);
        SetTrainingMode(false);
    }

    private protected override double PublishedConfidenceThreshold => 0.2;

    private DetectionImageTransform Transform(int imageHeight, int imageWidth)
    {
        if (ConfiguredInputSize() is not { } size)
            return DetectionImageTransform.Create(ImageResizeMode.ShortestEdge, imageHeight, imageWidth, _settings.ShortestSide, _settings.LongestSide);
        if (size.Height % CoarsestStride != 0 || size.Width % CoarsestStride != 0)
            throw new ArgumentException($"ABCNet needs an InputSize of multiples of {CoarsestStride}; got {size.Height}x{size.Width}.", nameof(Options.InputSize));
        return DetectionImageTransform.Create(ImageResizeMode.Stretch, imageHeight, imageWidth, size.Height, size.Width);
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
    /// Resizes the images (0 to 255), subtracts the mean, divides by the standard deviation and adds zeros at the bottom and the right up
    /// to multiples of 32.
    /// </summary>
    protected override Tensor<T> Preprocess(Tensor<T> image)
    {
        if (image.Shape[image.Rank - 3] != 3)
            throw new ArgumentException($"ABCNet takes images with three channels; got {image.Shape[image.Rank - 3]}.", nameof(image));
        var transform = Transform(image.Shape[image.Rank - 2], image.Shape[image.Rank - 1]);
        var batched = image.Rank == 3 ? Engine.Reshape(image, new[] { 1, image.Shape[0], image.Shape[1], image.Shape[2] }) : image;
        var prepared = transform.Pad(CvTensorOps<T>.NormalizeChannels(transform.Resize(batched), _settings.Mean, _settings.Deviation), 0.0);
        NoteResolvedInput(prepared);
        return prepared;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The detector's outputs over all locations: the text scores before the sigmoid, the distances to the box's sides in strides, the
    /// centre-ness before the sigmoid, and the control points in strides. What the texts say depends on where they are found and only
    /// comes with <c>Detect</c>.
    /// </remarks>
    protected override List<Tensor<T>> Forward(Tensor<T> input) => ForwardForLoss(input).Take(DetectionOutputs).ToList();

    /// <summary>The detector's outputs and the three maps the recognizer reads from.</summary>
    private protected override List<Tensor<T>> ForwardForLoss(Tensor<T> input)
    {
        var levels = _pyramid.Forward(EnsureBackbone.ExtractFeatures(input));
        var found = _detector.Forward(levels.Skip(1).ToList());
        return new List<Tensor<T>> { found.Scores, found.Boxes, found.Centerness, found.Curves, levels[0], levels[1], levels[2] };
    }

    private protected override List<Tensor<T>> ForwardForDetection(Tensor<T> input) => ForwardForLoss(input);

    /// <summary>The paper's schedule (Sec. 3.1): SGD whose learning rate falls to a tenth twice.</summary>
    protected override AiDotNet.Interfaces.IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateTrainingOptimizer()
        => new ReferenceSgdOptimizer<T>(this, _settings.LearningRate, _settings.Momentum, _settings.WeightDecay,
            _settings.Milestones.Length == 0 ? null : new MultiStepLRScheduler(_settings.LearningRate, _settings.Milestones, _settings.DecayFactor));

    /// <summary>Refuses texts the model cannot learn before anything changes.</summary>
    internal override TextDetectionTrainingBatch CompleteTargets(Tensor<T> images, TextDetectionTrainingBatch targets)
    {
        for (int i = 0; i < targets.ImageCount; i++) AbcTargets.Texts(targets[i], 1.0, 1.0, _settings);
        return targets;
    }

    /// <summary>The loss a training step minimizes, without taking the step.</summary>
    internal Tensor<T> TrainingLoss(Tensor<T> images, TextDetectionTrainingBatch targets, int imageWidth, int imageHeight)
        => TextDetectionLoss(ForwardForLoss(Preprocess(images)), targets, imageWidth, imageHeight);

    /// <summary>
    /// FCOS's three losses, a focal loss for the text scores, one minus the GIoU for the boxes and a cross-entropy for the centre-ness, and
    /// the control points' smooth L1 loss, each summed over its locations and divided by the number of text locations; and the CTC
    /// loss of the texts whose transcription is known, divided by their lengths and averaged.
    /// </summary>
    protected override Tensor<T> TextDetectionLoss(List<Tensor<T>> outputs, TextDetectionTrainingBatch targets, int imageWidth, int imageHeight)
    {
        var transform = Transform(imageHeight, imageWidth);
        var (inputHeight, inputWidth) = NetworkSize(imageHeight, imageWidth);
        var locations = AbcTargets.Locations(inputHeight, inputWidth);
        var texts = Enumerable.Range(0, targets.ImageCount).Select(b => AbcTargets.Texts(targets[b],
            (double)transform.ResizedWidth / imageWidth, (double)transform.ResizedHeight / imageHeight, _settings)).ToArray();
        var loss = DetectionLoss(outputs, texts, locations);
        var known = texts.SelectMany((list, image) => list.Where(text => text.Labels is not null).Select(text => (Image: image, Text: text))).ToArray();
        if (known.Length == 0 || _settings.RecognitionWeight == 0) return loss;
        var scores = Read(outputs, known.Select(k => k.Image).ToArray(), known.Select(k => k.Text.Box).ToArray(), known.Select(k => k.Text.Curves).ToArray(),
            out int[] order);
        return Engine.TensorAdd(loss, Weighted(RecognitionLoss(scores, order.Select(i => known[i].Text.Labels ?? Array.Empty<int>()).ToArray()),
            _settings.RecognitionWeight));
    }

    // One shape for all terms, because a reduction returns rank 0 or [1] depending on its path.
    private Tensor<T> Weighted(Tensor<T> loss, double weight)
        => Engine.TensorMultiplyScalar(Engine.Reshape(loss, new[] { 1 }), NumOps.FromDouble(weight));

    private Tensor<T> DetectionLoss(List<Tensor<T>> outputs, AbcText[][] texts, AbcTargets.Location[] locations)
    {
        int total = texts.Length * locations.Length;
        var isText = new double[total];
        var counted = new double[total];
        var rows = new List<int>();
        var matched = new List<(AbcTargets.Location Location, AbcText Text)>();
        for (int b = 0; b < texts.Length; b++)
        {
            int[] matches = AbcTargets.Match(locations, texts[b], _settings.Radius);
            for (int i = 0; i < matches.Length; i++)
            {
                int row = (b * locations.Length) + i;
                counted[row] = matches[i] == -2 ? 0.0 : 1.0;
                if (matches[i] < 0) continue;
                isText[row] = 1.0;
                rows.Add(row);
                matched.Add((locations[i], texts[b][matches[i]]));
            }
        }

        var logits = Engine.Reshape(outputs[0], new[] { total });
        double each = 1.0 / Math.Max(1, rows.Count);
        var loss = Weighted(Engine.ReduceSum(FocalLoss(logits, isText, counted), null), each);
        if (rows.Count == 0) return loss;

        int count = rows.Count;
        Tensor<T> Rows(Tensor<T> output, int columns) => CvTensorOps<T>.Select(Engine.Reshape(output, new[] { total, columns }), rows.ToArray(), 0);
        var strides = matched.Select(m => (double)AbcTargets.Strides[m.Location.Level]).ToArray();

        // left and top count downwards from the location, right and bottom upwards.
        var centers = Constant(matched.SelectMany(m => new[] { m.Location.X, m.Location.Y, m.Location.X, m.Location.Y }).ToArray(), count, 4);
        var steps = Constant(strides.SelectMany(s => new[] { -s, -s, s, s }).ToArray(), count, 4);
        var boxes = Engine.TensorAdd(centers, Engine.TensorMultiply(Rows(outputs[1], 4), steps));
        var goals = Constant(matched.SelectMany(m => new[] { m.Text.Box.X1, m.Text.Box.Y1, m.Text.Box.X2, m.Text.Box.Y2 }).ToArray(), count, 4);
        var overlap = Engine.ReduceSum(Engine.ScalarMinusTensor(NumOps.One, BoxOverlap<T>.GIoU(boxes, goals)), null);

        var centerness = Constant(matched.Select(m => Centerness(m.Location, m.Text.Box)).ToArray(), count, 1);
        var centerLogits = Rows(outputs[2], 1);
        var centerLoss = Engine.ReduceSum(Engine.TensorSubtract(Engine.Softplus(centerLogits), Engine.TensorMultiply(centerLogits, centerness)), null);

        double[] curves = matched.SelectMany((m, i) => m.Text.Curves.SelectMany(p => new[] { (p.X - m.Text.Box.X1) / strides[i], (p.Y - m.Text.Box.Y1) / strides[i] })).ToArray();
        var curveLoss = RcnnBoxLoss<T>.SmoothL1Sum(Rows(outputs[3], 2 * BezierAlign.ControlPointCount), curves, _settings.BezierBeta);

        loss = Engine.TensorAdd(loss, Weighted(overlap, each));
        loss = Engine.TensorAdd(loss, Weighted(centerLoss, each));
        return Engine.TensorAdd(loss, Weighted(curveLoss, each * _settings.BezierWeight / (2 * BezierAlign.ControlPointCount)));
    }

    private static Tensor<T> Constant(double[] values, params int[] shape) => new Tensor<double>(values, shape).Cast<T>();

    private static double Centerness(AbcTargets.Location location, (double X1, double Y1, double X2, double Y2) box)
    {
        double left = location.X - box.X1, right = box.X2 - location.X, top = location.Y - box.Y1, bottom = box.Y2 - location.Y;
        return Math.Sqrt(Math.Min(left, right) / Math.Max(left, right) * (Math.Min(top, bottom) / Math.Max(top, bottom)));
    }

    /// <summary>The focal loss <c>-alpha_t (1 - p_t)^gamma log(p_t)</c> of each location that counts, and 0 for the others.</summary>
    private Tensor<T> FocalLoss(Tensor<T> logits, double[] isText, double[] counted)
    {
        var text = Constant(isText, isText.Length);
        var entropy = Engine.TensorSubtract(Engine.Softplus(logits), Engine.TensorMultiply(logits, text));
        var loss = Engine.TensorMultiply(entropy, Constant(isText.Select((t, i) => counted[i] * (t > 0 ? _settings.Alpha : 1 - _settings.Alpha)).ToArray(), isText.Length));
        if (_settings.Gamma == 0) return loss;
        // 1 - p_t is 1 - p for a text and p for the rest.
        var wrong = Engine.TensorAdd(Engine.TensorMultiply(Engine.Sigmoid(logits), Constant(isText.Select(t => t > 0 ? -1.0 : 1.0).ToArray(), isText.Length)), text);
        return Engine.TensorMultiply(loss, Engine.TensorPower(wrong, NumOps.FromDouble(_settings.Gamma)));
    }

    private Tensor<T> RecognitionLoss(Tensor<T> scores, int[][] labels)
    {
        // CTCLoss reads the number of texts, and for each its length and its labels.
        double[] encoded = new[] { (double)labels.Length }.Concat(labels.SelectMany(l => new[] { (double)l.Length }.Concat(l.Select(label => (double)label)))).ToArray();
        var each = new CTCLoss<T>(_settings.Classes, blankIndex: _settings.Blank)
            .ComputePerSequenceTapeLoss(Engine.TensorLogSoftmax(scores, axis: -1), Constant(encoded, encoded.Length));
        return Engine.ReduceSum(Engine.TensorMultiply(each, Constant(labels.Select(l => 1.0 / ((double)l.Length * labels.Length)).ToArray(), labels.Length)), null);
    }

    /// <summary>The recognizer's scores for texts at the given curves, <c>[texts, columns, classes]</c>.</summary>
    /// <param name="outputs">What <see cref="ForwardForLoss"/> gave.</param>
    /// <param name="images">The image of each text.</param>
    /// <param name="boxes">The box of each text, whose size picks the level it is read from.</param>
    /// <param name="curves">The control points of each text, in pixels of the network's input.</param>
    /// <param name="order">Which text each row of the result belongs to.</param>
    private Tensor<T> Read(List<Tensor<T>> outputs, int[] images, (double X1, double Y1, double X2, double Y2)[] boxes, (double X, double Y)[][] curves,
        out int[] order)
    {
        var rows = CvTensorOps<T>.FromRows(boxes.Select(b => new[] { b.X1, b.Y1, b.X2, b.Y2 }.Select(NumOps.FromDouble).ToArray()).ToList(), 4);
        int[] levels = FpnRoIPooler<T>.AssignLevels(rows, ReadingStrides);
        var places = new List<int>();
        var samples = new List<Tensor<T>>();
        foreach (var group in Enumerable.Range(0, images.Length).GroupBy(i => (Image: images[i], Level: levels[i])))
        {
            var map = DetectionOutputBatching<T>.SliceItem(new List<Tensor<T>> { outputs[DetectionOutputs + group.Key.Level] }, group.Key.Image)[0];
            double stride = ReadingStrides[group.Key.Level];
            // The first cell's centre lies half a stride into the image.
            var points = group.Select(i => curves[i].Select(p => ((p.X / stride) - 0.5, (p.Y / stride) - 0.5)).ToArray()).ToArray();
            samples.Add(BezierAlign.SampleAll(Engine, map, points, _settings.SampleHeight, _settings.SampleWidth));
            places.AddRange(group);
        }
        order = places.ToArray();
        return _recognizer.Forward(samples.Count == 1 ? samples[0] : Engine.TensorConcatenate(samples.ToArray(), 0));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The locations above the threshold, the most certain ones of each level, compete by the overlap of their upright boxes. Each
    /// one left becomes a region with the polygon along its two curves, those curves' control points and the text read between them. They
    /// come back in the order of their confidence.
    /// </remarks>
    protected override List<TextRegion<T>> PostProcess(List<Tensor<T>> outputs, int imageWidth, int imageHeight, double confidenceThreshold)
    {
        var transform = Transform(imageHeight, imageWidth);
        var (inputHeight, inputWidth) = NetworkSize(imageHeight, imageWidth);
        var found = Candidates(outputs, AbcTargets.Locations(inputHeight, inputWidth), transform.ResizedWidth, transform.ResizedHeight, confidenceThreshold);
        if (found.Count == 0) return new List<TextRegion<T>>();
        string[] words = Transcribe(outputs, found);

        double scaleX = (double)imageWidth / transform.ResizedWidth, scaleY = (double)imageHeight / transform.ResizedHeight;
        var regions = new List<TextRegion<T>>();
        for (int i = 0; i < found.Count; i++)
        {
            var points = found[i].Curves.Select(p => (X: p.X * scaleX, Y: p.Y * scaleY)).ToArray();
            var upper = new CubicBezierCurve<double>(points.Take(4).ToArray());
            var lower = new CubicBezierCurve<double>(points.Skip(4).ToArray());
            double[] steps = Enumerable.Range(0, _settings.PointsPerCurve).Select(k => k / (_settings.PointsPerCurve - 1.0)).ToArray();
            var polygon = steps.Select(upper.Evaluate).Concat(steps.Reverse().Select(lower.Evaluate)).ToArray();
            if (TextTargetGeometry.Area(polygon) <= 0) continue; // the two curves coincide

            List<(T X, T Y)> Convert(IEnumerable<(double X, double Y)> list) => list.Select(p => (NumOps.FromDouble(p.X), NumOps.FromDouble(p.Y))).ToList();
            var region = TextRegion<T>.FromPolygon(Convert(polygon), NumOps.FromDouble(found[i].Score));
            region.Text = words[i];
            region.ControlPoints = Convert(points);
            region.RotationAngle = Math.Atan2(points[3].Y - points[0].Y, points[3].X - points[0].X) * 180.0 / Math.PI;
            regions.Add(region);
        }
        return regions;
    }

    /// <summary>A found text, in pixels of the network's input.</summary>
    private readonly record struct Candidate(double Score, (double X1, double Y1, double X2, double Y2) Box, (double X, double Y)[] Curves);

    private List<Candidate> Candidates(List<Tensor<T>> outputs, AbcTargets.Location[] locations, int width, int height, double threshold)
    {
        double[] Values(int output) => AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(outputs[output].ToArray());
        double[] logits = Values(0), boxes = Values(1), centers = Values(2), curves = Values(3);
        double Sigmoid(double x) => 1.0 / (1.0 + Math.Exp(-x));
        const int coordinates = 2 * BezierAlign.ControlPointCount;
        var candidates = Enumerable.Range(0, locations.Length)
            .Select(i => (Index: i, Score: Math.Sqrt(Sigmoid(logits[i]) * Sigmoid(centers[i])))).Where(c => c.Score > threshold)
            .GroupBy(c => locations[c.Index].Level).SelectMany(level => level.OrderByDescending(c => c.Score).Take(_settings.Candidates))
            .Select(c =>
            {
                var (x, y, level) = locations[c.Index];
                double stride = AbcTargets.Strides[level];
                double Side(int side) => boxes[(4 * c.Index) + side] * stride;
                double x1 = x - Side(0), y1 = y - Side(1);
                var points = Enumerable.Range(0, BezierAlign.ControlPointCount).Select(k => (
                    x1 + (curves[(coordinates * c.Index) + (2 * k)] * stride), y1 + (curves[(coordinates * c.Index) + (2 * k) + 1] * stride))).ToArray();
                return new Candidate(c.Score, (x1, y1, x + Side(2), y + Side(3)), points);
            }).OrderByDescending(c => c.Score);

        (double X1, double Y1, double X2, double Y2) Clip((double X1, double Y1, double X2, double Y2) b)
            => (Math.Min(Math.Max(b.X1, 0), width), Math.Min(Math.Max(b.Y1, 0), height), Math.Min(Math.Max(b.X2, 0), width), Math.Min(Math.Max(b.Y2, 0), height));
        var kept = new List<Candidate>();
        foreach (var candidate in candidates)
        {
            if (kept.Count == Options.MaxDetections) break;
            if (kept.All(better => Overlap(Clip(better.Box), Clip(candidate.Box)) <= _settings.NmsThreshold)) kept.Add(candidate);
        }
        return kept;
    }

    private static double Overlap((double X1, double Y1, double X2, double Y2) a, (double X1, double Y1, double X2, double Y2) b)
    {
        double common = Math.Max(Math.Min(a.X2, b.X2) - Math.Max(a.X1, b.X1), 0) * Math.Max(Math.Min(a.Y2, b.Y2) - Math.Max(a.Y1, b.Y1), 0);
        double all = ((a.X2 - a.X1) * (a.Y2 - a.Y1)) + ((b.X2 - b.X1) * (b.Y2 - b.Y1)) - common;
        return all > 0 ? common / all : 0.0;
    }

    /// <summary>What each text says: the likeliest class of each column, with repetitions merged and the blanks dropped.</summary>
    private string[] Transcribe(List<Tensor<T>> outputs, List<Candidate> found)
    {
        var scores = Read(outputs, new int[found.Count], found.Select(c => c.Box).ToArray(), found.Select(c => c.Curves).ToArray(), out int[] order);
        double[] values = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(scores.ToArray());
        int columns = scores.Shape[1], classes = scores.Shape[2];
        var words = new string[found.Count];
        for (int row = 0; row < order.Length; row++) words[order[row]] = Decode(values, row * columns * classes, columns, _settings);
        return words;
    }

    /// <summary>The text of one row of class scores, which start at <paramref name="start"/> and follow each other column by column.</summary>
    internal static string Decode(double[] scores, int start, int columns, ABCNetSettings settings)
    {
        var word = new System.Text.StringBuilder();
        int previous = settings.Blank;
        for (int column = 0; column < columns; column++)
        {
            int first = start + (column * settings.Classes), best = 0;
            for (int c = 1; c < settings.Classes; c++) if (scores[first + c] > scores[first + best]) best = c;
            if (best != previous && best != settings.Blank) word.Append(best == settings.Other ? '\uFFFD' : settings.Characters[best]);
            previous = best;
        }
        return word.ToString();
    }

    /// <inheritdoc/>
    protected override long GetHeadParameterCount() => _pyramid.GetParameterCount() + _detector.ParameterCount + _recognizer.ParameterCount;

    /// <inheritdoc/>
    /// <remarks>Reads this library's own files, given as a path or an address. The authors' weights may not be used commercially and are not supported.</remarks>
    public override async Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default)
    {
        string path = await DetectorCheckpoint.ResolveFileAsync(new WeightDownloader(), pathOrUrl, cancellationToken).ConfigureAwait(false);
        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream);
        if (stream.Length < 8 || reader.ReadInt32() != WeightFileMagic)
            throw new InvalidDataException("This is not an ABCNet weight file of this library: its first bytes are different.");
        int version = reader.ReadInt32();
        if (version != WeightFileVersion)
            throw new InvalidDataException($"The ABCNet weight file has version {version}, and this library reads version {WeightFileVersion}.");
        string shape = reader.ReadString();
        if (shape != WeightFileShape)
            throw new InvalidDataException($"The weight file holds an ABCNet with {shape}, but this model has {WeightFileShape}.");
        RestartWeightAveraging();
        EnsureDeferredShapesResolved();
        EnsureBackbone.ReadParameters(reader);
        _pyramid.ReadParameters(reader);
        foreach (var part in new AiDotNet.Interfaces.IParameterSource<T>[] { _detector, _recognizer })
        {
            var values = new T[checked((int)part.ParameterCount)];
            for (int i = 0; i < values.Length; i++) values[i] = NumOps.FromDouble(reader.ReadDouble());
            part.SetParameters(new Vector<T>(values));
        }
    }

    // Everything that decides the shape of the weights, and the meaning of the classes.
    private string WeightFileShape
        => FormattableString.Invariant($"{_settings.ResNet}, {_settings.Channels} feature channels, LSTMs {_settings.Hidden} wide and the characters \"{_settings.Characters}\"");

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
        foreach (var part in new AiDotNet.Interfaces.IParameterSource<T>[] { _detector, _recognizer })
            foreach (T value in part.GetParameters()) writer.Write(NumOps.ToDouble(value));
    }

    /// <summary>Loads a state dict with torchvision's FCOS names for the detector and <c>recognition.</c> before the recognizer's.</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        RestartWeightAveraging();
        EnsureDeferredShapesResolved();
        ((ResNet<T>)EnsureBackbone).LoadTorchWeights(source.WithPrefix("backbone.body."));
        _pyramid.LoadTorchWeights(source.WithPrefix("backbone.fpn."));
        _detector.LoadTorchWeights(source);
        _recognizer.LoadTorchWeights(source.WithPrefix("recognition."));
    }
}
