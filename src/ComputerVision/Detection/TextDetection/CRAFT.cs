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
/// CRAFT (Character Region Awareness for Text detection) text detector.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> CRAFT finds the words in a photograph by their letters. For every spot of the image it says how
/// likely that is the middle of a character, and how likely it lies between two characters of one word; joined together, the two
/// give the words, bent and tilted ones too.</para>
/// <para>
/// The network, the way from its scores to the texts and the published weights are those of the authors' clovaai/CRAFT-pytorch (MIT
/// licence); training follows the CRAFT training code in EasyOCR (Apache-2.0). <see cref="LoadWeightsAsync"/> reads the published
/// weights and <see cref="CRAFTOptions{T}"/> has every setting.
/// </para>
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
    private const int WeightFileMagic = 0x43524146; // "CRAF" in ASCII
    private const int WeightFileVersion = 5;

    /// <summary>What both sides of the network's input are a multiple of.</summary>
    private const int InputMultiple = 32;

    /// <summary>The network's input pixels per pixel of its score maps.</summary>
    private const int MapStride = 2;

    private readonly CraftDecoderNetwork<T> _decoder;
    private readonly CraftLinkRefiner<T>? _refiner;

    [Scratch]
    private readonly CRAFTSettings _settings;

    /// <inheritdoc/>
    public override string Name => "CRAFT";

    /// <summary>Creates a CRAFT with random weights.</summary>
    /// <param name="options">The options; <see cref="CRAFTOptions{T}"/> has CRAFT's own settings.</param>
    /// <exception cref="ArgumentException">A setting is out of range, or two do not fit together.</exception>
    public CRAFT(TextDetectionOptions<T> options) : base(options)
    {
        _settings = CRAFTSettings.Create(options);
        Backbone = new VGG16BNBackbone<T>();
        var random = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();
        _decoder = new CraftDecoderNetwork<T>(Backbone.OutputChannels, _settings.Width, random);
        if (_settings.LinkRefiner) _refiner = new CraftLinkRefiner<T>(2 + _decoder.FeatureChannels, random);
        SetTrainingMode(false);
    }

    private protected override double PublishedConfidenceThreshold => 0.7;

    /// <inheritdoc/>
    /// <remarks>The link refiner stays in inference mode, because training does not touch it.</remarks>
    public override void SetTrainingMode(bool training)
    {
        base.SetTrainingMode(training);
        _decoder?.SetTrainingMode(training);
        _refiner?.SetTrainingMode(false);
    }

    private DetectionImageTransform Transform(int imageHeight, int imageWidth)
    {
        if (ConfiguredInputSize() is not { } size)
            return DetectionImageTransform.CreateMagnified(imageHeight, imageWidth, _settings.Magnification, _settings.LongestSide);
        if (size.Height % InputMultiple != 0 || size.Width % InputMultiple != 0)
            throw new ArgumentException($"CRAFT needs an InputSize of multiples of {InputMultiple}; got {size.Height}x{size.Width}.", nameof(Options.InputSize));
        return DetectionImageTransform.Create(ImageResizeMode.Stretch, imageHeight, imageWidth, size.Height, size.Width, PixelInterpolation.OpenCv);
    }

    private protected override (int Height, int Width) NetworkSize(int imageHeight, int imageWidth)
    {
        var transform = Transform(imageHeight, imageWidth);
        return (transform.ResizedHeight + transform.Bottom, transform.ResizedWidth + transform.Right);
    }

    /// <inheritdoc/>
    /// <remarks>The parameters do not depend on the image's size, so the smallest one serves.</remarks>
    protected override int[] DeferredParameterProbeShape => new[] { 1, 3, InputMultiple, InputMultiple };

    /// <summary>
    /// Resizes the images (0 to 255) as OpenCV does, adds black pixels at the bottom and the right up to multiples of 32, subtracts the
    /// mean and divides by the standard deviation.
    /// </summary>
    protected override Tensor<T> Preprocess(Tensor<T> image)
    {
        if (image.Shape[image.Rank - 3] != 3)
            throw new ArgumentException($"CRAFT takes images with three channels; got {image.Shape[image.Rank - 3]}.", nameof(image));
        var transform = Transform(image.Shape[image.Rank - 2], image.Shape[image.Rank - 1]);
        var batched = image.Rank == 3 ? Engine.Reshape(image, new[] { 1, image.Shape[0], image.Shape[1], image.Shape[2] }) : image;
        var prepared = CvTensorOps<T>.NormalizeChannels(transform.Apply(batched, 0.0), _settings.Mean, _settings.Deviation);
        NoteResolvedInput(prepared);
        return prepared;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The maps <c>[batch, 2, height / 2, width / 2]</c> of the character and the link scores and, with the link refiner, the map
    /// <c>[batch, 1, height / 2, width / 2]</c> of its link scores. The scores are not limited to 0..1.
    /// </remarks>
    protected override List<Tensor<T>> Forward(Tensor<T> input)
    {
        var (scores, features) = _decoder.Forward(EnsureBackbone.ExtractFeatures(input));
        var outputs = new List<Tensor<T>> { scores };
        if (_refiner is not null) outputs.Add(_refiner.Forward(scores, features));
        return outputs;
    }

    /// <summary>The scores without the link refiner's, which training leaves alone.</summary>
    private protected override List<Tensor<T>> ForwardForLoss(Tensor<T> input)
        => new() { _decoder.Forward(EnsureBackbone.ExtractFeatures(input)).Scores };

    /// <summary>The published training's optimizer: Adam with weight decay and a learning rate that falls in steps.</summary>
    protected override AiDotNet.Interfaces.IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateTrainingOptimizer()
        => new ReferenceAdamOptimizer<T>(this, _settings.LearningRate, _settings.WeightDecay,
            new AiDotNet.LearningRateSchedulers.StepLRScheduler(_settings.LearningRate, stepSize: _settings.DecaySteps, gamma: _settings.DecayFactor));

    /// <summary>
    /// Gives every text the boxes of its characters: the annotated ones, those the network finds by the length of the transcription
    /// (Sec. 3.2.2), or the text divided evenly. The number of characters of a text without a transcription is estimated from its
    /// proportions.
    /// </summary>
    internal override TextDetectionTrainingBatch CompleteTargets(Tensor<T> images, TextDetectionTrainingBatch targets)
    {
        int height = images.Shape[images.Rank - 2], width = images.Shape[images.Rank - 1], plane = height * width;
        if (images.Shape[images.Rank - 3] != 3)
            throw new ArgumentException($"CRAFT takes images with three channels; got {images.Shape[images.Rank - 3]}.", nameof(images));
        bool wasTraining = IsTrainingMode;
        double[]? pixels = null;
        try
        {
            return new TextDetectionTrainingBatch(Enumerable.Range(0, targets.ImageCount).Select(b =>
            {
                double[][,]? image = null;
                return targets[b].Select(target =>
                {
                    if (target.Ignore || target.Characters is not null || TextTargetGeometry.Area(target.Points) < 1.0) return target;
                    if (image is null)
                    {
                        pixels ??= AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(images.ToArray());
                        image = Enumerable.Range(0, 3).Select(c =>
                        {
                            var values = new double[height, width];
                            Buffer.BlockCopy(pixels, ((b * 3) + c) * plane * sizeof(double), values, 0, plane * sizeof(double));
                            return values;
                        }).ToArray();
                    }
                    return WithCharacters(target, image);
                }).ToList();
            }).ToList());
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    private TextPolygonTarget WithCharacters(TextPolygonTarget target, double[][,] image)
    {
        var word = WordCorners(target.Points);
        bool isRead = target.Transcription is { } transcription && transcription.Any(c => !char.IsWhiteSpace(c));
        double along = Length(word[0], word[1]), across = Length(word[1], word[2]);
        string text = isRead ? target.Transcription ?? ""
            : new string('x', Math.Max(1, (int)Math.Round(Math.Max(along, across) / Math.Max(Math.Min(along, across), 1.0))));
        var found = CraftCharacterFinder.Find(image, word, text, isRead && _settings.WeakSupervision ? new CraftCharacterFinder.WordScorer(ScoreWord) : null,
            _settings.Foreground, _settings.Background, _settings.MinimumWordConfidence);
        return found is null ? target
            : new TextPolygonTarget(target.Points, target.Transcription, ignore: false, found.Boxes) { CharacterConfidence = found.Confidence };
    }

    /// <summary>A text's four corners, clockwise from the first one given. A polygon with more is replaced by the rectangle around it.</summary>
    private static (double X, double Y)[] WordCorners(IReadOnlyList<(double X, double Y)> points)
    {
        if (points.Count != 4)
        {
            var rectangle = TextTargetGeometry.MinAreaRectangle(points);
            // Reading starts at the left end of the longer side.
            return Length(rectangle[0], rectangle[1]) >= Length(rectangle[1], rectangle[2]) ? rectangle
                : new[] { rectangle[3], rectangle[0], rectangle[1], rectangle[2] };
        }
        return TextTargetGeometry.SignedArea(points) >= 0 ? points.ToArray() : new[] { points[0], points[3], points[2], points[1] };
    }

    private static double Length((double X, double Y) a, (double X, double Y) b)
        => Math.Sqrt(((b.X - a.X) * (b.X - a.X)) + ((b.Y - a.Y) * (b.Y - a.Y)));

    /// <summary>The network's character scores for one straightened word.</summary>
    private double[] ScoreWord(double[] planes, int width)
    {
        const int height = CraftCharacterFinder.WordHeight;
        var word = new Tensor<T>(new[] { 1, 3, height, width });
        AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(planes, word.AsWritableSpan());
        SetTrainingMode(false);
        using var noGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var scores = ForwardForLoss(CvTensorOps<T>.NormalizeChannels(word, _settings.Mean, _settings.Deviation))[0];
        return AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(scores.ToArray()).Take(scores.Shape[2] * scores.Shape[3]).ToArray();
    }

    /// <summary>The loss a training step minimizes, without taking the step.</summary>
    internal Tensor<T> TrainingLoss(Tensor<T> images, TextDetectionTrainingBatch targets, int imageWidth, int imageHeight)
    {
        var completed = CompleteTargets(images, targets);
        return TextDetectionLoss(ForwardForLoss(Preprocess(images)), completed, imageWidth, imageHeight);
    }

    /// <summary>
    /// The paper's loss (Eq. 1), the squared distance of both maps from their targets weighted by the confidence in each word, summed
    /// for each map and image over the mean of the text pixels and the mean of the hardest others.
    /// </summary>
    protected override Tensor<T> TextDetectionLoss(List<Tensor<T>> outputs, TextDetectionTrainingBatch targets, int imageWidth, int imageHeight)
    {
        var scores = outputs[0];
        int batch = scores.Shape[0], height = scores.Shape[2], width = scores.Shape[3];
        var transform = Transform(imageHeight, imageWidth);
        double scaleX = (double)transform.ResizedWidth / imageWidth, scaleY = (double)transform.ResizedHeight / imageHeight;
        var gaussian = CraftTargets.Gaussian(_settings.GaussianDeviation);
        var maps = Enumerable.Range(0, batch)
            .Select(b => BuildTargets(targets[b], scaleX, scaleY, width * MapStride, height * MapStride, gaussian, _settings)).ToArray();
        var wanted = MapTensor(maps.Select(m => new[] { m.Characters, m.Links }).ToList());
        var confidence = MapTensor(maps.Select(m => new[] { m.Confidence, m.Confidence }).ToList());
        var loss = Engine.TensorMultiply(Engine.TensorSquare(Engine.TensorSubtract(scores, wanted)), confidence);
        return Engine.ReduceSum(Engine.TensorMultiply(loss, BalancedWeights(loss, wanted)), null);
    }

    /// <summary>
    /// What each pixel's loss counts: in each map of each image, the text pixels share a weight of 1, and so do the background pixels
    /// with the largest losses. The selection itself has no gradient.
    /// </summary>
    private Tensor<T> BalancedWeights(Tensor<T> loss, Tensor<T> wanted)
        => AiDotNet.Training.CompiledStepHostValue<T>.Compute("CRAFTBalancedWeights", new[] { loss, wanted }, loss.Shape.ToArray(),
            (inputs, output) =>
            {
                double[] losses = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(inputs[0].ToArray());
                double[] target = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(inputs[1].ToArray());
                int batch = inputs[0].Shape[0], pixels = inputs[0].Shape[2] * inputs[0].Shape[3];
                var weights = new double[losses.Length];
                for (int start = 0; start < losses.Length; start += pixels)
                    Balance(losses, target, start, pixels, _settings.PositiveThreshold, _settings.NegativeRatio, _settings.MinimumNegatives, 1.0 / batch, weights);
                AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(weights, output.AsWritableSpan());
            });

    private static void Balance(double[] losses, double[] target, int start, int pixels, double threshold, double ratio, int minimum,
        double share, double[] weights)
    {
        var negatives = new List<double>();
        for (int i = start; i < start + pixels; i++) if (target[i] < threshold) negatives.Add(losses[i]);
        int positives = pixels - negatives.Count;
        for (int i = start; i < start + pixels; i++) if (target[i] >= threshold) weights[i] = share / positives;
        if (negatives.Count == 0) return;

        // All of them where they are fewer than wanted. Without text there is nothing to measure the number by but the minimum.
        double wanted = positives == 0 ? minimum : negatives.Count < ratio * positives ? negatives.Count : Math.Max(minimum, ratio * positives);
        // The published code cannot take more pixels than the map has; the mean is then over the whole map.
        wanted = Math.Min(wanted, pixels);
        int keep = Math.Min((int)wanted, negatives.Count);
        double smallest = keep < negatives.Count && keep > 0 ? HardNegativeSelection.KthLargest(negatives.ToArray(), keep) : double.NegativeInfinity;
        int equal = keep - negatives.Count(value => value > smallest);
        for (int i = start; i < start + pixels; i++)
            if (target[i] < threshold && (losses[i] > smallest || (losses[i] == smallest && equal-- > 0))) weights[i] = share / wanted;
    }

    /// <summary>
    /// The targets of one image, drawn at the size of the network's input and halved: the characters' scores, the links' scores, and the
    /// confidence, which is 0 in texts to ignore, a word's own inside it and 1 elsewhere.
    /// </summary>
    internal static (double[,] Characters, double[,] Links, double[,] Confidence) BuildTargets(IReadOnlyList<TextPolygonTarget> texts,
        double scaleX, double scaleY, int inputWidth, int inputHeight, double[,] gaussian, CRAFTSettings settings)
    {
        var characters = new double[inputHeight, inputWidth];
        var links = new double[inputHeight, inputWidth];
        var confidence = new double[inputHeight / MapStride, inputWidth / MapStride];
        for (int y = 0; y < inputHeight / MapStride; y++) for (int x = 0; x < inputWidth / MapStride; x++) confidence[y, x] = 1.0;
        foreach (var text in texts)
        {
            bool learned = !text.Ignore && text.Characters is not null;
            double trust = learned ? text.CharacterConfidence : 0.0;
            var filled = TextContourGeometry.Fill(
                TextTargetGeometry.Scale(text.Points, scaleX, scaleY).Select(p => ((int)p.X, (int)p.Y)).ToArray(), 0, 0, inputWidth, inputHeight);
            for (int y = 0; y < inputHeight / MapStride; y++)
                for (int x = 0; x < inputWidth / MapStride; x++)
                    if (filled[(y * MapStride * inputWidth) + (x * MapStride)]) confidence[y, x] = trust;
            if (!learned || text.Characters is null) continue;

            var boxes = text.Characters.Select(box => TextTargetGeometry.Scale(box, scaleX, scaleY)).ToArray();
            foreach (var box in boxes) CraftTargets.Draw(characters, gaussian, box, settings.CharacterEnlargement);
            for (int i = 0; i + 1 < boxes.Length; i++)
                CraftTargets.Draw(links, gaussian, CraftTargets.LinkBox(boxes[i], boxes[i + 1]), settings.LinkEnlargement);
        }
        return (CraftTargets.Halve(characters), CraftTargets.Halve(links), confidence);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// A text is a connected group of character and link pixels; its confidence is its highest character score, at most 1. The texts come
    /// back in the order of their confidence.
    /// </remarks>
    protected override List<TextRegion<T>> PostProcess(List<Tensor<T>> outputs, int imageWidth, int imageHeight, double confidenceThreshold)
    {
        int height = outputs[0].Shape[2], width = outputs[0].Shape[3], pixels = height * width;
        double[] scores = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(outputs[0].ToArray());
        double[] links = outputs.Count > 1 ? AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(outputs[1].ToArray()) : scores.Skip(pixels).ToArray();
        // The published code scales both sides by the resize's factor, not by the ratio of the rounded sizes.
        double scaleX, scaleY;
        if (ConfiguredInputSize() is { } size) (scaleX, scaleY) = ((double)imageWidth / size.Width, (double)imageHeight / size.Height);
        else scaleX = scaleY = Math.Max(1.0 / _settings.Magnification, (double)Math.Max(imageHeight, imageWidth) / _settings.LongestSide);

        var texts = CraftDecoder.Decode(scores.Take(pixels).ToArray(), links, height, width, confidenceThreshold, _settings.CharacterThreshold,
            _settings.LinkThreshold, _settings.MinimumPixels, _settings.Polygons);
        return texts.OrderByDescending(t => t.Score).Take(Options.MaxDetections).Select(text =>
        {
            var region = TextRegion<T>.FromPolygon((text.Outline ?? text.Box)
                    .Select(p => (NumOps.FromDouble(p.X * MapStride * scaleX), NumOps.FromDouble(p.Y * MapStride * scaleY))).ToList(),
                NumOps.FromDouble(Math.Min(Math.Max(text.Score, 0.0), 1.0)));
            region.RegionType = _refiner is null ? TextRegionType.Word : TextRegionType.Line;
            region.RotationAngle = Math.Atan2((text.Box[1].Y - text.Box[0].Y) * scaleY, (text.Box[1].X - text.Box[0].X) * scaleX) * 180.0 / Math.PI;
            return region;
        }).ToList();
    }

    /// <inheritdoc/>
    protected override long GetHeadParameterCount() => _decoder.ParameterCount + (_refiner?.ParameterCount ?? 0);

    /// <inheritdoc/>
    /// <remarks>
    /// Reads this library's own files and the authors' checkpoints, given as a path or an address. With
    /// <see cref="CRAFTOptions{T}.UseLinkRefiner"/>, the published weights are two files: load each with one call.
    /// The authors' links to both files are gone. EasyOCR's release (Apache-2.0) still has the detector's, and copies elsewhere can be compared
    /// with it by hash. The refiner's file is only found on mirrors, such as huggingface.co/Manbehindthemadness/craft_mlt_25k, so
    /// nothing confirms that it is the authors' own.
    /// </remarks>
    public override async Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default)
    {
        string path = await DetectorCheckpoint.ResolveFileAsync(new WeightDownloader(), pathOrUrl, cancellationToken).ConfigureAwait(false);
        if (DetectorCheckpoint.IsTorch(path))
        {
            static bool Unused(string name) => name.EndsWith("num_batches_tracked", StringComparison.Ordinal);
            if (DetectorCheckpoint.Holds(path, CraftLinkRefiner<T>.FirstWeight))
                DetectorCheckpoint.Load(path, Name, CraftLinkRefiner<T>.FirstWeight, LoadRefinerTorchWeights, Unused);
            else
                DetectorCheckpoint.Load(path, Name, CraftDecoderNetwork<T>.FirstWeight, LoadTorchWeights, Unused);
            return;
        }

        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream);
        if (reader.ReadInt32() != WeightFileMagic) throw new InvalidDataException("This is not a CRAFT weight file: its first bytes are different.");
        int version = reader.ReadInt32();
        if (version != WeightFileVersion)
            throw DetectorCheckpoint.UnsupportedVersion(Name, version, WeightFileVersion, (1, "0.233.0 or earlier"), (2, "0.234.0 or later"));
        string shape = reader.ReadString();
        if (shape != WeightFileShape)
            throw new InvalidDataException($"The weight file holds a CRAFT with {shape}, but this model has {WeightFileShape}.");
        RestartWeightAveraging();
        EnsureDeferredShapesResolved();
        EnsureBackbone.ReadParameters(reader);
        _decoder.ReadParameters(reader);
        _refiner?.ReadParameters(reader);
    }

    // Everything that decides the shape of the weights.
    private string WeightFileShape
        => FormattableString.Invariant($"a decoder width of {_settings.Width} and {(_refiner is null ? "no" : "a")} link refiner");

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
        _decoder.WriteParameters(writer);
        _refiner?.WriteParameters(writer);
    }

    /// <summary>Loads a state dict of the authors' CRAFT.</summary>
    internal void LoadTorchWeights(ModelLoading.TorchTensorSource source)
    {
        // Checked before any weight changes.
        if (source.ShapeOf(CraftDecoderNetwork<T>.FirstWeight) is { } recorded && recorded[0] != _settings.Width)
            throw new InvalidDataException($"The checkpoint's decoder has a width of {recorded[0]}, but this CRAFT has {_settings.Width}; set DecoderWidth to match.");
        RestartWeightAveraging();
        EnsureDeferredShapesResolved();
        ((VGG16BNBackbone<T>)EnsureBackbone).LoadTorchWeights(source.WithPrefix("basenet."));
        _decoder.LoadTorchWeights(source);
    }

    /// <summary>Loads a state dict of the authors' link refiner.</summary>
    internal void LoadRefinerTorchWeights(ModelLoading.TorchTensorSource source)
    {
        if (_refiner is null) throw new InvalidOperationException("The checkpoint holds CRAFT's link refiner, which this model does not have; set UseLinkRefiner.");
        if (_settings.Width != 512)
            throw new InvalidOperationException($"The published link refiner needs a DecoderWidth of 512; this CRAFT has {_settings.Width}.");
        EnsureDeferredShapesResolved();
        _refiner.LoadTorchWeights(source);
    }
}
