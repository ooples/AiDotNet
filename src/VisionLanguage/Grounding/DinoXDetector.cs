using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>DINO-X as a detector a model runs: prompts of every kind to tokens, detection with masks and keypoints, and the
/// loss of each training stage.</summary>
internal sealed class DinoXDetector<T> : IGroundingDetector<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;
    private readonly DINOXOptions _options;
    private readonly Random _random;
    private OwlQueries? _tokens;
    private long _steps;

    public DinoXDetector(IEngine engine, List<LayerBase<T>> layers, DINOXOptions options, int seed)
    {
        if (options.ImageMean is not { Length: 3 } mean || options.ImageStd is not { Length: 3 } deviation
            || mean.Concat(deviation).Any(v => double.IsNaN(v) || double.IsInfinity(v)) || deviation.Any(v => v <= 0))
            throw new ArgumentException("ImageMean and ImageStd must each hold three finite values, and ImageStd positive ones.", nameof(options));
        if (options.CustomPrompts.Any(string.IsNullOrWhiteSpace) || options.CustomPrompts.Select(Name).Distinct().Count() != options.CustomPrompts.Length)
            throw new ArgumentException("Every custom prompt needs a name of its own.", nameof(options));
        if (options.CustomPrompts.Any(p => p.Contains(".")))
            throw new ArgumentException("A custom prompt's name must not contain a period, which separates the phrases of a caption.", nameof(options));
        if (options.MaskLossPoints < 1 || !(options.PointPromptRate >= 0 && options.PointPromptRate <= 1))
            throw new ArgumentException("MaskLossPoints must be at least 1, and PointPromptRate between 0 and 1.", nameof(options));
        if (options.TrainingStage == DINOXTrainingStage.PromptTuning && options.CustomPrompts.Length == 0)
            throw new ArgumentException("Prompt tuning trains CustomPrompts: name at least one.", nameof(options));
        if (options.NmsThreshold is { } iou && !(iou >= 0 && iou <= 1))
            throw new ArgumentException("NmsThreshold must be between 0 and 1, or null to keep overlapping boxes.", nameof(options));
        _engine = engine;
        _options = options;
        _random = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 3);
        Network = new DinoXNetwork<T>(engine, layers, options.NetworkConfiguration, seed);
        foreach (var layer in Network.PretrainedLayers) layer.LearningRateScale = options.PretrainedLearningRate / options.LearningRate;
    }

    public DinoXNetwork<T> Network { get; }

    /// <inheritdoc/>
    public bool Training
    {
        get => Network.Detector.Training;
        // The second stage leaves the model itself frozen, batch statistics included.
        set => Network.Detector.Training = value && _options.TrainingStage == DINOXTrainingStage.Grounding;
    }

    /// <inheritdoc/>
    public IReadOnlyList<LayerBase<T>>? TrainedLayers => _options.TrainingStage switch
    {
        DINOXTrainingStage.PersonKeypoints => Network.KeypointLayers(0),
        DINOXTrainingStage.HandKeypoints => Network.KeypointLayers(1),
        DINOXTrainingStage.PromptTuning => Network.CustomPromptLayers,
        _ => Network.GroundingLayers,
    };

    /// <inheritdoc/>
    public void LoadTorchWeights(ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    /// <inheritdoc/>
    public Tensor<T> Normalize(Tensor<T> images)
    {
        var mean = new Tensor<T>(ConversionsHelper.FromDoubles<T>(_options.ImageMean), new[] { 1, 3, 1, 1 });
        var scale = new Tensor<T>(ConversionsHelper.FromDoubles<T>(Array.ConvertAll(_options.ImageStd, s => 1.0 / s)), new[] { 1, 3, 1, 1 });
        return _engine.TensorMultiply(_engine.TensorSubtract(images, _engine.TensorBroadcastTo(mean, images._shape)), _engine.TensorBroadcastTo(scale, images._shape));
    }

    /// <inheritdoc/>
    public Tensor<T> ImageTokens(Tensor<T> images) => _engine.TensorConcatenate(Network.Detector.ProjectImage(Normalize(images)).Select(m => _engine.TensorPermute(
        _engine.Reshape(m, new[] { m.Shape[0], m.Shape[1], m.Shape[2] * m.Shape[3] }), new[] { 0, 2, 1 })).ToArray(), 1);

    // How names compare: without case or surrounding space.
    private static string Name(string phrase) => phrase.Trim().ToLowerInvariant();

    /// <summary>The distinct period-separated phrases of a caption.</summary>
    public static List<string> Phrases(string caption)
    {
        if (caption is null) throw new ArgumentNullException(nameof(caption));
        var phrases = caption.Split('.').Select(Name).Where(p => p.Length > 0).Distinct().ToList();
        if (phrases.Count == 0) throw new ArgumentException("The caption names nothing: write phrases such as \"cat . remote control .\".", nameof(caption));
        return phrases;
    }

    /// <inheritdoc/>
    public int ClassOf(string phrase, IReadOnlyList<string> categories)
    {
        for (int c = 0; c < categories.Count; c++)
            if (Name(categories[c]) == phrase) return c;
        return -1;
    }

    private int CustomIndex(string phrase) => Array.FindIndex(_options.CustomPrompts, p => Name(p) == phrase);

    /// <summary>The prompt token of each phrase <c>[P, Dim]</c>: a custom prompt's own embedding, or CLIP's of the words.</summary>
    public Tensor<T> Tokens(IReadOnlyList<string> phrases)
    {
        var words = phrases.Where(p => CustomIndex(p) < 0).ToList();
        var parts = new List<Tensor<T>>();
        if (words.Count > 0)
        {
            var tokenizer = _options.Tokenizer ?? throw new InvalidOperationException(
                "Describing objects in words needs DINOXOptions.Tokenizer, for example ClipTokenizerFactory.FromPretrained(vocabPath, mergesPath).");
            _tokens ??= new OwlQueries(tokenizer, _options.VocabSize, _options.MaxPhraseLength);
            var (ids, ends) = _tokens.Encode(words);
            parts.Add(Network.TextPrompts(_tokens.Ids<T>(ids), new Tensor<double>(ends, new[] { ends.Length }).Cast<T>()));
        }
        if (words.Count == phrases.Count) return parts[0];
        parts.Add(Network.CustomPrompts());
        var rows = phrases.Select(p => (double)(CustomIndex(p) is var custom && custom >= 0 ? words.Count + custom : words.IndexOf(p))).ToArray();
        return _engine.TensorEmbeddingLookupFromFloatIndices(parts.Count == 1 ? parts[0] : _engine.TensorConcatenate(parts.ToArray(), 0),
            new Tensor<double>(rows, new[] { rows.Length }).Cast<T>());
    }

    /// <summary>The token <c>[1, Dim]</c> of a prompt: its words', its examples' (the mean over the images they are on), or the
    /// mean of both.</summary>
    private Tensor<T> Token(DINOXPrompt<T> prompt, List<Tensor<T>> searched)
    {
        if (prompt is null || string.IsNullOrWhiteSpace(prompt.Name)) throw new ArgumentException("Every prompt needs a name.", nameof(prompt));
        var examples = prompt.Examples ?? Array.Empty<DINOXExample<T>>();
        Tensor<T>? visual = null;
        foreach (var example in examples)
        {
            var maps = example.Image is null ? searched : Network.Detector.ProjectImage(Normalize(GroundingDinoDetector<T>.Batched(_engine, example.Image)));
            var marks = (example.Boxes ?? Array.Empty<GroundingBox>()).Select(b => new DinoXVisualPrompt(CenterSize(b)))
                .Concat((example.Points ?? Array.Empty<GroundingKeypoint>()).Select(p => new DinoXVisualPrompt(new[] { p.X, p.Y }))).ToList();
            if (marks.Count == 0) throw new ArgumentException($"An example of \"{prompt.Name}\" has neither a box nor a point.", nameof(prompt));
            var token = Network.VisualPrompts(maps, new[] { (IReadOnlyList<DinoXVisualPrompt>)marks });
            visual = visual is null ? token : _engine.TensorAdd(visual, token);
        }
        if (visual is not null) visual = _engine.TensorMultiplyScalar(visual, NumOps.FromDouble(1.0 / examples.Count));
        if (visual is not null && prompt.Text is null) return visual;
        var text = Tokens(new[] { Name(prompt.Text ?? prompt.Name) });
        return visual is null ? text : _engine.TensorMultiplyScalar(_engine.TensorAdd(text, visual), NumOps.FromDouble(0.5));
    }

    private static double[] CenterSize(GroundingBox box)
    {
        if (!(box.X2 > box.X1 && box.Y2 > box.Y1)) throw new ArgumentException($"The box of \"{box.Phrase}\" has no area.", nameof(box));
        return new[] { (box.X1 + box.X2) / 2, (box.Y1 + box.Y2) / 2, box.X2 - box.X1, box.Y2 - box.Y1 };
    }

    private static void RequireOne(Tensor<T> image)
    {
        if (image.Shape[0] != 1) throw new ArgumentException("Grounding reads one image at a time.", nameof(image));
    }

    /// <inheritdoc/>
    public List<GroundingDetection<T>> Ground(Tensor<T> image, string caption)
    {
        RequireOne(image);
        var phrases = Phrases(caption);
        return GroundingDinoDetector<T>.Evaluate(this, () => Apart(Read(Network.Detect(Network.Detector.ProjectImage(Normalize(image)), Tokens(phrases)), phrases))
            .Select(d => d.Region).ToList());
    }

    /// <summary>The objects the prompts ask for, strongest first, with the asked-for outputs.</summary>
    public List<DINOXDetection<T>> Perceive(Tensor<T> image, IReadOnlyList<DINOXPrompt<T>> prompts, DINOXOutputs outputs)
    {
        RequireOne(image);
        if (prompts is null || prompts.Count == 0) throw new ArgumentException("Give at least one prompt.", nameof(prompts));
        return GroundingDinoDetector<T>.Evaluate(this, () =>
        {
            var maps = Network.Detector.ProjectImage(Normalize(image), out var strideFour);
            var output = Network.Detect(maps, _engine.TensorConcatenate(prompts.Select(p => Token(p, maps)).ToArray(), 0));
            var order = Comparer<T>.Default;
            var found = Apart(Read(output, prompts.Select(p => p.Name).ToList())).OrderByDescending(d => d.Region.Score, order)
                .ThenByDescending(d => d.Region.Logit, order).Take(_options.MaxDetections).ToList();
            var result = found.Select(d => new DINOXDetection<T>(d.Region)).ToList();
            if (found.Count == 0 || outputs == DINOXOutputs.Boxes) return result;

            var rows = new Tensor<double>(found.Select(d => (double)d.Query).ToArray(), new[] { found.Count }).Cast<T>();
            var (queries, boxes) = Selected(output, rows);
            if (outputs.HasFlag(DINOXOutputs.Masks))
            {
                int h = image.Shape[2], w = image.Shape[3];
                var logits = Network.Masks(output, strideFour ?? throw new InvalidOperationException("The backbone returned no stride-4 map."), queries);
                logits = ComputerVision.Segmentation.OpenVocabulary.OpenVocabOps.Resize(
                    _engine.Reshape(logits, new[] { 1, found.Count, logits.Shape[1], logits.Shape[2] }), h, w);
                var masks = _engine.Reshape(ComputerVision.Segmentation.Common.MaskStatistics.SigmoidGreaterThan(logits, 0.5), new[] { found.Count, h, w });
                for (int i = 0; i < found.Count; i++)
                    result[i] = result[i] with { Mask = _engine.Reshape(_engine.TensorSlice(masks, new[] { i, 0, 0 }, new[] { 1, h, w }), new[] { h, w }) };
            }
            if (outputs.HasFlag(DINOXOutputs.PersonKeypoints))
            {
                var points = Points(0, output, queries, boxes);
                for (int i = 0; i < found.Count; i++) result[i] = result[i] with { PersonKeypoints = points[i] };
            }
            if (outputs.HasFlag(DINOXOutputs.HandKeypoints))
            {
                var points = Points(1, output, queries, boxes);
                for (int i = 0; i < found.Count; i++) result[i] = result[i] with { HandKeypoints = points[i] };
            }
            return result;
        });
    }

    private GroundingKeypoint[][] Points(int head, GroundingDinoOutput<T> output, Tensor<T> queries, Tensor<T> boxes)
    {
        var (points, visibility) = Network.Keypoints(head, output, queries, boxes);
        int m = queries.Shape[0], n = visibility[^1].Shape[1];
        var at = points[^1].Contiguous().Cast<double>().ToArray();
        var seen = visibility[^1].Contiguous().Cast<double>().ToArray();
        return Enumerable.Range(0, m).Select(i => Enumerable.Range(i * n, n)
            .Select(c => new GroundingKeypoint(at[2 * c], at[2 * c + 1], seen[c] > 0)).ToArray()).ToArray();
    }

    // The queries [M, Dim] and boxes [M, 4] of the last layer at the given rows.
    private (Tensor<T> Queries, Tensor<T> Boxes) Selected(GroundingDinoOutput<T> output, Tensor<T> rows)
    {
        var queries = output.Queries ?? throw new InvalidOperationException("The detector returned no queries.");
        int count = queries.Shape[1];
        return (_engine.TensorEmbeddingLookupFromFloatIndices(_engine.Reshape(queries, new[] { count, queries.Shape[2] }), rows),
            _engine.TensorEmbeddingLookupFromFloatIndices(_engine.Reshape(output.Boxes[^1], new[] { count, 4 }), rows));
    }

    private List<(GroundingDetection<T> Region, int Query)> Apart(List<(GroundingDetection<T> Region, int Query)> found)
        => GroundingDinoDetector<T>.WithoutOverlaps(_engine, found, d => d.Region, _options.NmsThreshold);

    // Every query whose best prompt scores above the threshold, named after that prompt, in query order.
    private List<(GroundingDetection<T> Region, int Query)> Read(GroundingDinoOutput<T> output, IReadOnlyList<string> names)
    {
        var logits = output.Logits[^1];
        int queries = logits.Shape[1], width = logits.Shape[2];
        var scored = _engine.TensorSlice(_engine.Reshape(logits, new[] { queries, width }), new[] { 0, 0 }, new[] { queries, names.Count });
        var best = _engine.ReduceMax(scored, new[] { 1 }, false, out var winners);
        var kept = ComputerVision.Segmentation.Common.MaskStatistics.SigmoidGreaterThan(best, _options.ConfidenceThreshold).ToArray();
        var scores = _engine.TensorSigmoid(best).ToArray();
        var bestLogits = best.ToArray();
        var boxes = _engine.Reshape(output.Boxes[^1], new[] { queries, 4 });
        var center = boxes.ToArray();
        var corners = GroundingDinoLoss<T>.Corners(_engine, boxes).ToArray();
        var none = EqualityComparer<T>.Default;
        var found = new List<(GroundingDetection<T>, int)>();
        for (int q = 0; q < queries; q++)
            if (!none.Equals(kept[q], NumOps.Zero))
                found.Add((new GroundingDetection<T>(corners[4 * q], corners[4 * q + 1], corners[4 * q + 2], corners[4 * q + 3], scores[q], names[winners[q]])
                {
                    Logit = bestLogits[q], CenterSize = (center[4 * q], center[4 * q + 1], center[4 * q + 2], center[4 * q + 3]),
                }, q));
        return found;
    }

    /// <inheritdoc/>
    public Func<Tensor<T>, Tensor<T>> Objective(GroundingSample<T> sample, bool training)
    {
        if (sample.Boxes is null) throw new ArgumentException("The sample has no list of boxes.", nameof(sample));
        var phrases = Phrases(sample.Caption);
        var named = sample.Boxes.Select(b =>
        {
            int index = phrases.IndexOf(Name(b.Phrase));
            return index >= 0 ? index : throw new ArgumentException($"\"{b.Phrase}\" is not one of the caption's phrases: {string.Join(", ", phrases)}.", nameof(sample));
        }).ToArray();
        var boxes = sample.Boxes.Select(CenterSize).ToArray();
        var stage = _options.TrainingStage;
        if (stage is DINOXTrainingStage.PersonKeypoints or DINOXTrainingStage.HandKeypoints)
            return KeypointObjective(sample, phrases, new GroundingTarget(boxes, named), stage == DINOXTrainingStage.PersonKeypoints ? 0 : 1);
        if (stage == DINOXTrainingStage.PromptTuning && phrases.All(p => CustomIndex(p) < 0))
            throw new ArgumentException($"Prompt tuning trains the custom prompts, but the caption names none of them: {string.Join(", ", _options.CustomPrompts)}.", nameof(sample));

        Tensor<T>? masks = null;
        if (sample.Masks is not null && stage == DINOXTrainingStage.Grounding)
        {
            if (sample.Masks.Rank != 3 || sample.Masks.Shape[0] != boxes.Length)
                throw new ArgumentException($"Masks must be [boxes, h, w] with one mask for each of the {boxes.Length} boxes.", nameof(sample));
            if (boxes.Length > 0) masks = sample.Masks;
        }

        // T-Rex2's cycle: words in one step, the sample's own boxes or points in the next.
        List<IReadOnlyList<DinoXVisualPrompt>>? marks = null;
        var present = named.Distinct().OrderBy(p => p).ToList();
        if (training && stage == DINOXTrainingStage.Grounding && _options.AlternateVisualPrompts && _steps++ % 2 == 1 && present.Count > 0)
        {
            marks = present.Select(p => (IReadOnlyList<DinoXVisualPrompt>)Marks(boxes.Where((_, i) => named[i] == p).ToList())).ToList();
            named = named.Select(p => present.IndexOf(p)).ToArray();
            phrases = present.Select(p => phrases[p]).ToList();
        }
        // An evaluation reads the same points every time.
        var points = training ? _random : Tensors.Helpers.RandomHelper.CreateSeededRandom(0);
        var target = new GroundingTarget(boxes, named);
        return x => GroundingLoss(x, phrases, marks, target, masks, points.NextDouble);
    }

    // One to all of a category's boxes, or their centers.
    private List<DinoXVisualPrompt> Marks(List<double[]> boxes)
    {
        int count = _random.Next(1, boxes.Count + 1);
        bool points = _random.NextDouble() < _options.PointPromptRate;
        return boxes.OrderBy(_ => _random.NextDouble()).Take(count).Select(b => new DinoXVisualPrompt(points ? new[] { b[0], b[1] } : b)).ToList();
    }

    // Each prompt is one token, so each phrase's map is that token alone.
    private List<double[]>[] TokenMaps(int count)
    {
        int width = Network.Configuration.Detector.MaxTextLength;
        return new[] { Enumerable.Range(0, count).Select(i => { var map = new double[width]; map[i] = 1; return map; }).ToList() };
    }

    private Tensor<T> GroundingLoss(Tensor<T> image, List<string> phrases, List<IReadOnlyList<DinoXVisualPrompt>>? marks, GroundingTarget target,
        Tensor<T>? masks, Func<double> uniform)
    {
        RequireOne(image);
        var maps = Network.Detector.ProjectImage(Normalize(image), out var strideFour);
        var prompts = marks is null ? Tokens(phrases) : Network.VisualPrompts(maps, marks);
        var output = Network.Detect(maps, prompts);
        var loss = new GroundingDinoLoss<T>(_engine);
        var tokens = TokenMaps(phrases.Count);
        var total = loss.Compute(output, tokens, output.TokenMask, new[] { target });
        if (marks is not null && _options.AlignmentLossWeight > 0 && _options.Tokenizer is not null)
            total = _engine.TensorAdd(total, Weighted(DinoXLoss<T>.Alignment(_engine, prompts, Tokens(phrases)), _options.AlignmentLossWeight));
        if (masks is not null && strideFour is not null)
        {
            var (queries, _) = Selected(output, loss.Match(output, tokens, new[] { target }));
            var (entropy, dice) = DinoXLoss<T>.Masks(_engine, Network.Masks(output, strideFour, queries), masks, _options.MaskLossPoints, uniform);
            total = _engine.TensorAdd(total, _engine.TensorAdd(Weighted(entropy, _options.MaskLossWeight), Weighted(dice, _options.DiceLossWeight)));
        }
        return total;
    }

    private Func<Tensor<T>, Tensor<T>> KeypointObjective(GroundingSample<T> sample, List<string> phrases, GroundingTarget target, int head)
    {
        var tolerances = DinoXLoss<T>.Tolerances[head];
        if (sample.Keypoints is not { } keypoints || keypoints.Count != target.Boxes.Length || keypoints.Count == 0
            || keypoints.Any(k => k is null || k.Count != tolerances.Length))
            throw new ArgumentException($"This stage trains on samples with {tolerances.Length} keypoints for each box.", nameof(sample));
        return x =>
        {
            RequireOne(x);
            var output = Network.Detect(Network.Detector.ProjectImage(Normalize(x)), Tokens(phrases));
            var (queries, boxes) = Selected(output, new GroundingDinoLoss<T>(_engine).Match(output, TokenMaps(phrases.Count), new[] { target }));
            var (points, visibility) = Network.Keypoints(head, output, queries, boxes);
            var (l1, similarity, sight) = DinoXLoss<T>.Keypoints(_engine, points, visibility, keypoints, target.Boxes, tolerances);
            return _engine.TensorAdd(Weighted(l1, _options.KeypointLossWeight),
                _engine.TensorAdd(Weighted(similarity, _options.KeypointSimilarityLossWeight), Weighted(sight, _options.VisibilityLossWeight)));
        };
    }

    private Tensor<T> Weighted(Tensor<T> loss, double weight) => _engine.TensorMultiplyScalar(loss, NumOps.FromDouble(weight));
}
