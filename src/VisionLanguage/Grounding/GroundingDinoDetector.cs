using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>What the detector reads from a model's options.</summary>
internal interface IGroundingDetectorOptions
{
    /// <summary>The network the options describe.</summary>
    GroundingDinoConfiguration NetworkConfiguration { get; }

    double[] ImageMean { get; }

    double[] ImageStd { get; }

    /// <summary>The token probability a query's best token must exceed.</summary>
    double ConfidenceThreshold { get; }

    /// <summary>The token probability above which a token joins the phrase.</summary>
    double TextThreshold { get; }

    int MaxDetections { get; }

    /// <summary>The IoU above which the weaker of two boxes is dropped, or null to keep all.</summary>
    double? NmsThreshold { get; }
}

/// <summary>What <see cref="GroundingDetectorBase{T}"/> runs: a detector over the model's layers.</summary>
internal interface IGroundingDetector<T>
{
    /// <summary>Whether dropout, stochastic depth and batch statistics are active.</summary>
    bool Training { get; set; }

    /// <summary>Images in 0..1 as the backbone reads them.</summary>
    Tensor<T> Normalize(Tensor<T> images);

    /// <summary>The image tokens before they meet the prompts, <c>[B, tokens, Dim]</c>.</summary>
    Tensor<T> ImageTokens(Tensor<T> images);

    /// <summary>The regions of one image (a batch of one) that a caption's phrases name.</summary>
    List<GroundingDetection<T>> Ground(Tensor<T> image, string caption);

    /// <summary>The category a detection's phrase stands for, or -1.</summary>
    int ClassOf(string phrase, IReadOnlyList<string> categories);

    /// <summary>The training loss as a function of the sample's image (a batch of one).</summary>
    /// <param name="sample">The sample; what cannot be trained on is refused here.</param>
    /// <param name="training">Whether the loss is of a training step, whose choices may be random, or of an evaluation.</param>
    Func<Tensor<T>, Tensor<T>> Objective(GroundingSample<T> sample, bool training);

    /// <summary>The parts the configured stage trains, or null for all.</summary>
    IReadOnlyList<LayerBase<T>>? TrainedLayers { get; }

    void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source);
}

/// <summary>
/// Grounding DINO as a detector a model runs: the network its options describe, the official image normalization,
/// detection (<c>predict</c>), and the paper's loss on grounded phrases. Grounding DINO, Grounding DINO 1.5 and Grounded SAM 2 run it.
/// </summary>
internal sealed class GroundingDinoDetector<T> : IGroundingDetector<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;

    public GroundingDinoDetector(IEngine engine, List<LayerBase<T>> layers, IGroundingDetectorOptions options, int seed)
    {
        var configuration = options.NetworkConfiguration;
        if (configuration.Text is not { VocabSize: >= 30522 })
            throw new ArgumentException("Grounding DINO reads BERT-base-uncased token ids; VocabSize must be at least 30522.", nameof(options));
        if (options.ImageMean is not { Length: 3 } mean || options.ImageStd is not { Length: 3 } deviation)
            throw new ArgumentException("ImageMean and ImageStd must each hold three values: red, green and blue.", nameof(options));
        if (mean.Concat(deviation).Any(v => double.IsNaN(v) || double.IsInfinity(v)) || deviation.Any(v => v <= 0))
            throw new ArgumentException("ImageMean must be finite and ImageStd finite and positive.", nameof(options));
        if (options.NmsThreshold is { } iou && !(iou >= 0 && iou <= 1))
            throw new ArgumentException("NmsThreshold must be between 0 and 1, or null to keep overlapping boxes.", nameof(options));
        _engine = engine;
        Options = options;
        Network = new GroundingDinoNetwork<T>(engine, layers, configuration);
        Network.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
        Network.SeedRandom(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1));
        Network.Training = false;   // the normalization layers start in training mode; a training step switches it on
    }

    /// <inheritdoc/>
    public bool Training
    {
        get => Network.Training;
        set => Network.Training = value;
    }

    /// <inheritdoc/>
    public int ClassOf(string phrase, IReadOnlyList<string> categories) => GroundingDinoPrompt.ClassOf(phrase, categories);

    /// <inheritdoc/>
    public IReadOnlyList<LayerBase<T>>? TrainedLayers => null;

    /// <inheritdoc/>
    public void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    /// <inheritdoc/>
    public Func<Tensor<T>, Tensor<T>> Objective(GroundingSample<T> sample, bool training)
    {
        if (sample.Masks is not null || sample.Keypoints is not null)
            throw new NotSupportedException("Grounding DINO has no mask or keypoint head: leave out the sample's Masks and Keypoints, or train DINOX.");
        var (prompt, target) = Supervision(sample.Caption, sample.Boxes);
        return x => Loss(x, prompt, target);
    }

    /// <inheritdoc cref="Evaluate{TResult}(IGroundingDetector{T}, Func{TResult})"/>
    public TResult Evaluate<TResult>(Func<TResult> run) => Evaluate(this, run);

    /// <summary>Runs <paramref name="run"/> with dropout off, batch statistics frozen and nothing recorded, whatever mode the
    /// detector is in, and then puts that mode back.</summary>
    internal static TResult Evaluate<TResult>(IGroundingDetector<T> detector, Func<TResult> run)
    {
        bool training = detector.Training;
        if (training) detector.Training = false;
        try
        {
            using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
            return run();
        }
        finally
        {
            if (training) detector.Training = true;
        }
    }

    public IGroundingDetectorOptions Options { get; }

    public GroundingDinoNetwork<T> Network { get; }

    /// <summary>An RGB image <c>[3, H, W]</c> as a batch of one, or a batch <c>[B, 3, H, W]</c> as given.</summary>
    public static Tensor<T> Batched(IEngine engine, Tensor<T> image)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (image.Rank == 3) image = engine.Reshape(image, new[] { 1, image.Shape[0], image.Shape[1], image.Shape[2] });
        if (image.Rank != 4 || image.Shape[1] != 3)
            throw new ArgumentException($"Expected RGB images [3, H, W] or [B, 3, H, W]; got [{string.Join(", ", image.Shape.ToArray())}].", nameof(image));
        return image;
    }

    /// <summary>The official transform: images in 0..1 normalized by the options' mean and deviation (ImageNet's).</summary>
    public Tensor<T> Normalize(Tensor<T> images)
    {
        var meanValues = new double[3];
        var scaleValues = new double[3];
        for (int c = 0; c < 3; c++)
        {
            meanValues[c] = Options.ImageMean[c];
            scaleValues[c] = 1.0 / Options.ImageStd[c];
        }
        var mean = new Tensor<T>(ConversionsHelper.FromDoubles<T>(meanValues), new[] { 1, 3, 1, 1 });
        var scale = new Tensor<T>(ConversionsHelper.FromDoubles<T>(scaleValues), new[] { 1, 3, 1, 1 });
        var shape = images._shape;
        return _engine.TensorMultiply(_engine.TensorSubtract(images, _engine.TensorBroadcastTo(mean, shape)), _engine.TensorBroadcastTo(scale, shape));
    }

    /// <summary>The image tokens before they meet the text, every level flattened and concatenated, <c>[B, tokens, Dim]</c>.</summary>
    public Tensor<T> ImageTokens(Tensor<T> images)
    {
        var maps = Network.ProjectImage(Normalize(images));
        int b = maps[0].Shape[0], d = maps[0].Shape[1];
        return _engine.TensorConcatenate(
            maps.Select(m => _engine.TensorPermute(_engine.Reshape(m, new[] { b, d, m.Shape[2] * m.Shape[3] }), new[] { 0, 2, 1 })).ToArray(), 1);
    }

    /// <summary>The official <c>predict</c> on one image (a batch of one) and a caption.</summary>
    public List<GroundingDetection<T>> Ground(Tensor<T> image, string caption)
    {
        if (image.Shape[0] != 1) throw new ArgumentException("Grounding reads one image at a time.", nameof(image));
        var prompt = GroundingDinoPrompt.Create(caption);
        var output = Evaluate(() => Network.Forward(Normalize(image), prompt.IdMatrix, prompt.Mask));
        return WithoutOverlaps(_engine, prompt.Detections(output, 0, Options.ConfidenceThreshold, Options.TextThreshold), d => d, Options.NmsThreshold);
    }

    /// <summary>The <see cref="GroundingDetectorOptions.MaxDetections"/> highest-scoring detections, in query order.</summary>
    public List<GroundingDetection<T>> Strongest(IReadOnlyList<GroundingDetection<T>> detections)
        => Strongest(detections, Options.MaxDetections);

    /// <summary>
    /// The <paramref name="maxDetections"/> highest-scoring detections, in query order. Scores that tie are ranked by
    /// their logits: in a narrow <typeparamref name="T"/> every confident query's sigmoid rounds to 1, and ranking those
    /// by query order would keep the earliest queries instead of the strongest.
    /// </summary>
    internal static List<GroundingDetection<T>> Strongest(IReadOnlyList<GroundingDetection<T>> detections, int maxDetections)
    {
        if (detections.Count <= maxDetections) return detections.ToList();
        var order = Comparer<T>.Default;
        var keep = new HashSet<int>(Enumerable.Range(0, detections.Count)
            .OrderByDescending(i => detections[i].Score, order)
            .ThenByDescending(i => detections[i].Logit, order)
            .Take(maxDetections));
        return detections.Where((_, i) => keep.Contains(i)).ToList();
    }

    /// <summary>
    /// The detections left by greedy non-maximum suppression over all of them (<c>torchvision.ops.nms</c>), in their order: the
    /// weaker of two whose IoU exceeds <paramref name="threshold"/> is dropped. A null threshold keeps every detection.
    /// </summary>
    internal static List<TItem> WithoutOverlaps<TItem>(IEngine engine, List<TItem> found, Func<TItem, GroundingDetection<T>> region,
        double? threshold)
    {
        if (threshold is not { } iou || found.Count < 2) return found;
        var regions = found.Select(region).ToList();
        var order = Comparer<T>.Default;
        var rank = new int[found.Count];
        int next = found.Count;
        foreach (int i in Enumerable.Range(0, found.Count).OrderByDescending(i => regions[i].Score, order)
            .ThenByDescending(i => regions[i].Logit, order))
            rank[i] = next--;
        var boxes = engine.TensorSlice(GroundingRows<T>.Boxes(regions), new[] { 0, 0 }, new[] { found.Count, 4 });
        var kept = new HashSet<int>(engine.Nms(boxes, new Tensor<int>(rank, new[] { found.Count }).Cast<T>(), iou).ToArray());
        return found.Where((_, i) => kept.Contains(i)).ToList();
    }

    /// <summary>The caption and its boxes as the network and the loss read them.</summary>
    public static (GroundingDinoPrompt Prompt, GroundingTarget Target) Supervision(string caption, IReadOnlyList<GroundingBox> boxes)
    {
        if (boxes is null) throw new ArgumentNullException(nameof(boxes));
        var prompt = GroundingDinoPrompt.Create(caption);
        var targets = new double[boxes.Count][];
        var phrases = new int[boxes.Count];
        for (int i = 0; i < boxes.Count; i++)
        {
            var box = boxes[i];
            if (!(box.X2 > box.X1 && box.Y2 > box.Y1))
                throw new ArgumentException($"Box {i} (\"{box.Phrase}\") has no area.", nameof(boxes));
            targets[i] = new[] { (box.X1 + box.X2) / 2, (box.Y1 + box.Y2) / 2, box.X2 - box.X1, box.Y2 - box.Y1 };
            phrases[i] = prompt.PhraseIndex(box.Phrase);
        }
        return (prompt, new GroundingTarget(targets, phrases));
    }

    /// <summary>The paper's loss on one image (a batch of one), recorded on the tape.</summary>
    public Tensor<T> Loss(Tensor<T> image, GroundingDinoPrompt prompt, GroundingTarget target)
    {
        if (image.Shape[0] != 1) throw new ArgumentException("A grounding step reads one image and its caption.", nameof(image));
        var ids = prompt.IdMatrix;
        var mask = prompt.Mask;
        return new GroundingDinoLoss<T>(_engine).Compute(Network.Forward(Normalize(image), ids, mask), ids, mask, new[] { target });
    }
}
