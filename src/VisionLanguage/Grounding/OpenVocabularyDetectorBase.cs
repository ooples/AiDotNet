using AiDotNet.ComputerVision.Segmentation;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>
/// What OWL-ViT and OWLv2 share: finding objects by their names or by an example image, and training on boxes with names.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Use <see cref="OWLViT{T}"/> or <see cref="OWLv2{T}"/>. Tell the model what to look for, in words
/// or with a picture of it, and get the boxes.</para>
/// </remarks>
public abstract partial class OpenVocabularyDetectorBase<T> : VisionLanguageModelBase<T>, IVisualGroundingModel<T>, IGroundingTrainable<T>,
    ISampleObjectiveModel<T, GroundingSample<T>>
{
    private const int RememberedPhrases = 10000;

    private readonly OpenVocabularyDetectorOptions _detectorOptions;
    private readonly List<string> _seenPhrases = new();
    private readonly HashSet<string> _seenSet = new(StringComparer.Ordinal);
    private readonly Random _random;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private OwlNetwork<T>? _network;
    private OwlQueries? _queries;
    private bool _disposed;

    /// <summary>The network.</summary>
    internal OwlNetwork<T> Network => _network ?? throw new InvalidOperationException("The network is not initialized.");

    private protected OpenVocabularyDetectorBase(NeuralNetworkArchitecture<T> architecture, OpenVocabularyDetectorOptions options)
        : base(architecture, maxGradNorm: 1.0)
    {
        if (!(options.LearningRate > 0) || !(options.TextLearningRate >= 0))
            throw new ArgumentException("LearningRate must be above 0, and TextLearningRate 0 or more.", nameof(options));
        if (options.PromptTemplates.Concat(options.TrainingPromptTemplates).Any(t => t is null || !t.Contains("{}")))
            throw new ArgumentException("Every prompt template needs {} where the query goes.", nameof(options));
        if (options.MaxDetections < 1 || options.MinNegativeQueries < 0)
            throw new ArgumentException("MaxDetections must be at least 1, and MinNegativeQueries 0 or more.", nameof(options));
        _detectorOptions = options;
        Options = options;
        _random = Tensors.Helpers.RandomHelper.CreateSeededRandom((options.Seed ?? 42) + 2);
        base.ImageSize = options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = options.VisionDim;
        InitializeLayers();
        foreach (var layer in Network.TextLayers) layer.LearningRateScale = options.TextLearningRate / options.LearningRate;
    }

    private protected void UseOptimizer(IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer) => _optimizer = optimizer;

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    /// <summary>The width of the image tokens <see cref="EncodeImage"/> returns.</summary>
    public int EmbeddingDimension => _detectorOptions.VisionDim;
    int IVisualEncoder<T>.ImageSize => _detectorOptions.ImageSize;
    int IVisualEncoder<T>.ImageChannels => 3;

    /// <summary>The most boxes reported for an image, the highest scoring ones.</summary>
    public int MaxDetections => _detectorOptions.MaxDetections;

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_detectorOptions is null || _network is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException($"{GetType().Name.Split('`')[0]} builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new OwlNetwork<T>(Engine, layers, Configure(_detectorOptions.NetworkConfiguration, _detectorOptions), _detectorOptions.Seed ?? 42);
        Layers.AddRange(layers);
    }

    // What a model adds to the settings that all of these detectors share. The base constructor calls it.
    private protected virtual OwlConfiguration Configure(OwlConfiguration shared, OpenVocabularyDetectorOptions options) => shared;

    /// <summary>Loads an official checkpoint's state dict (Hugging Face names).</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    private OwlQueries Queries => _queries ??= new OwlQueries(
        _detectorOptions.Tokenizer ?? throw new InvalidOperationException(
            "Reading words needs CLIP's tokenizer, which is not shipped: set the option Tokenizer, for example to "
            + "ClipTokenizerFactory.FromPretrained(\"vocab.json\", \"merges.txt\")."),
        _detectorOptions.VocabSize, _detectorOptions.MaxQueryLength);

    // An image in 0..1 as the network reads it: padded with gray at the bottom and right to a square, then resized. Scale turns
    // a fraction of the square into a fraction of the image's width and height.
    private (Tensor<T> Square, double ScaleX, double ScaleY) Prepare(Tensor<T> image)
    {
        var x = GroundingDinoDetector<T>.Batched(Engine, image);
        int h = x.Shape[2], w = x.Shape[3], side = Math.Max(h, w), size = _detectorOptions.ImageSize;
        if (h != w)
        {
            var gray = NumOps.FromDouble(0.5);
            var padding = h < w ? new[] { x.Shape[0], 3, side - h, w } : new[] { x.Shape[0], 3, h, side - w };
            x = Engine.TensorConcatenate(new[] { x, Tensor<T>.CreateDefault(padding, gray) }, h < w ? 2 : 3);
        }
        if (side != size) x = SpatialResampling.ResizeSkimageLinear(Engine, x, size, size);
        return (x, (double)side / w, (double)side / h);
    }

    /// <summary>
    /// The feature of every image patch, <c>[patches, VisionDim]</c> (or <c>[B, patches, VisionDim]</c>), from which its box and
    /// scores are computed. Images are RGB in 0..1 of any size.
    /// </summary>
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        return Tokens(image);
    }

    private Tensor<T> Tokens(Tensor<T> image)
    {
        var (features, _) = Network.EncodeImage(Prepare(image).Square, training: false);
        return image.Rank == 3
            ? features
            : Engine.Reshape(features, new[] { image.Shape[0], features.Shape[0] / image.Shape[0], features.Shape[1] });
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) => Tokens(input);

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Tokens(input);

    /// <summary>The boxes of what the caption's phrases name, each with the phrase that fits best, highest score first.</summary>
    /// <param name="image">One RGB image <c>[3, H, W]</c> with values in 0..1.</param>
    /// <param name="caption">Period-separated phrases, such as "cat . remote control .".</param>
    public IReadOnlyList<GroundingDetection<T>> Ground(Tensor<T> image, string caption)
        => Find(image, OwlQueries.Phrases(caption), _detectorOptions.ConfidenceThreshold, _detectorOptions.MaxDetections);

    /// <summary>Every box of at least <paramref name="threshold"/>, at most <paramref name="most"/> of them.</summary>
    internal List<GroundingDetection<T>> Find(Tensor<T> image, IReadOnlyList<string> phrases, double threshold, int most)
    {
        ThrowIfDisposed();
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        string[] templates = _detectorOptions.PromptTemplates.Length > 0 ? _detectorOptions.PromptTemplates : ["{}"];
        var texts = templates.SelectMany(t => phrases.Select(p => OwlQueries.Prompt(t, p))).ToList();
        var (ids, ends) = Queries.Encode(texts);
        var queries = Network.EncodeQueries(Queries.Ids<T>(ids), Vector(ends), training: false);
        return Detections(image, queries, phrases, templates.Length, threshold, most);
    }

    /// <summary>The boxes that show what an example image shows, highest score first.</summary>
    /// <param name="image">One RGB image <c>[3, H, W]</c> with values in 0..1.</param>
    /// <param name="example">An RGB image of the object to look for.</param>
    /// <param name="exampleBox">Where the object is in the example, as fractions; without it, the object the model finds most
    /// prominent (<see cref="OWLv2{T}"/> only). Its phrase names the detections.</param>
    /// <exception cref="ArgumentException">The model has no objectness score and no box was given.</exception>
    public IReadOnlyList<GroundingDetection<T>> FindLike(Tensor<T> image, Tensor<T> example, GroundingBox? exampleBox = null)
    {
        ThrowIfDisposed();
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        var (square, scaleX, scaleY) = Prepare(example);
        if (square.Shape[0] != 1) throw new ArgumentException("Give one example image.", nameof(example));
        var (features, _) = Network.EncodeImage(square, training: false);
        var embeddings = Network.ClassEmbeddings(features);
        var predicted = Network.Detect(square, embeddings, training: false);
        int chosen;
        if (exampleBox is not null)
        {
            var corners = new[] { exampleBox.X1 / scaleX, exampleBox.Y1 / scaleY, exampleBox.X2 / scaleX, exampleBox.Y2 / scaleY };
            chosen = OwlExample.TokenFor(corners, Doubles(predicted.Boxes), Doubles(embeddings));
        }
        else
        {
            var objectness = Doubles(predicted.Objectness
                ?? throw new ArgumentException($"{GetType().Name.Split('`')[0]} needs to know where the object is in the example: give its box.", nameof(exampleBox)));
            chosen = Array.IndexOf(objectness, objectness.Max());
        }
        var query = Engine.TensorSlice(embeddings, new[] { chosen, 0 }, new[] { 1, embeddings.Shape[1] });
        return Detections(image, query, new[] { exampleBox?.Phrase ?? "example" }, 1, _detectorOptions.ConfidenceThreshold, _detectorOptions.MaxDetections);
    }

    // The queries are the phrases once per template; a phrase's score is the mean probability over the templates.
    private List<GroundingDetection<T>> Detections(Tensor<T> image, Tensor<T> queries, IReadOnlyList<string> phrases, int templates,
        double threshold, int most)
    {
        var (square, scaleX, scaleY) = Prepare(image);
        if (square.Shape[0] != 1) throw new ArgumentException("Detection reads one image [3, H, W].", nameof(image));
        var output = Network.Detect(square, queries, training: false);
        double[] logits = Doubles(output.Logits), boxes = Doubles(output.Boxes);
        int tokens = output.Boxes.Shape[1], count = phrases.Count;
        var found = new List<(int Token, int Phrase, double Score)>();
        for (int t = 0; t < tokens; t++)
        {
            int best = 0;
            double score = -1;
            for (int p = 0; p < count; p++)
            {
                double sum = 0;
                for (int k = 0; k < templates; k++) sum += 1.0 / (1.0 + Math.Exp(-logits[t * templates * count + k * count + p]));
                if (sum / templates > score) (best, score) = (p, sum / templates);
            }
            if (score >= threshold) found.Add((t, best, score));
        }
        var strongest = found.OrderByDescending(f => f.Score).ThenBy(f => f.Token).Take(most).ToList();
        var values = new double[strongest.Count * 5];
        for (int i = 0; i < strongest.Count; i++)
        {
            int b = strongest[i].Token * 4;
            values[i * 5] = (boxes[b] - boxes[b + 2] / 2) * scaleX;
            values[i * 5 + 1] = (boxes[b + 1] - boxes[b + 3] / 2) * scaleY;
            values[i * 5 + 2] = (boxes[b] + boxes[b + 2] / 2) * scaleX;
            values[i * 5 + 3] = (boxes[b + 1] + boxes[b + 3] / 2) * scaleY;
            values[i * 5 + 4] = strongest[i].Score;
        }
        var typed = Vector(values).ToArray();
        return strongest.Select((s, i) => new GroundingDetection<T>(typed[i * 5], typed[i * 5 + 1], typed[i * 5 + 2], typed[i * 5 + 3],
            typed[i * 5 + 4], phrases[s.Phrase])).ToList();
    }

    private static double[] Doubles(Tensor<T> x) => x.Contiguous().Cast<double>().ToArray();

    private static Tensor<T> Vector(double[] values) => new Tensor<double>(values, new[] { values.Length }).Cast<T>();

    /// <summary><see cref="Ground"/> as rows <c>[n, 5]</c> of (x1, y1, x2, y2, score).</summary>
    public Tensor<T> GroundText(Tensor<T> image, string textQuery) => GroundingRows<T>.Boxes(Ground(image, textQuery));

    /// <summary>Rows <c>[n, 6]</c> of (x1, y1, x2, y2, class, score), the class being the index of the category.</summary>
    public Tensor<T> DetectObjects(Tensor<T> image, IReadOnlyList<string> categories)
    {
        if (categories is null || categories.Count == 0) throw new ArgumentException("Name at least one category.", nameof(categories));
        var phrases = categories.Select(OwlQueries.Canonical).ToList();
        if (phrases.Any(p => p.Length == 0) || phrases.Distinct().Count() != phrases.Count)
            throw new ArgumentException("Every category needs a name of its own in English letters or digits.", nameof(categories));
        return GroundingRows<T>.Classified(Find(image, phrases, _detectorOptions.ConfidenceThreshold, _detectorOptions.MaxDetections), phrases);
    }

    /// <summary>One training step on an image, its caption and the boxes its phrases name.</summary>
    /// <param name="image">One RGB image <c>[3, H, W]</c> with values in 0..1.</param>
    /// <param name="caption">Period-separated phrases, such as "cat . remote control ."; one without a box is not in the image.</param>
    /// <param name="boxes">The boxes, each naming one of the caption's phrases.</param>
    public void TrainGrounding(Tensor<T> image, string caption, IReadOnlyList<GroundingBox> boxes) => Step(image, caption, boxes);

    private T Step(Tensor<T> image, string caption, IReadOnlyList<GroundingBox> boxes)
    {
        ThrowIfDisposed();
        var (square, scaleX, scaleY) = Prepare(image);
        var (phrases, target) = Supervision(caption, boxes, scaleX, scaleY, _random);
        var queries = WithNegatives(phrases, target.Queries.SelectMany(q => q).Distinct().Count());
        var templates = _detectorOptions.TrainingPromptTemplates;
        if (templates.Length > 0) queries = queries.Select(q => OwlQueries.Prompt(templates[_random.Next(templates.Length)], q)).ToList();
        var loss = TrainWithCustomObjective(square, square, Objective(queries, target, training: true), _optimizer);
        Remember(phrases);
        return loss;
    }

    private Func<Tensor<T>, Tensor<T>, Tensor<T>> Objective(IReadOnlyList<string> texts, OwlTarget target, bool training)
    {
        var (idValues, endValues) = Queries.Encode(texts);
        Tensor<T> ids = Queries.Ids<T>(idValues), ends = Vector(endValues);
        return (x, _) => OwlLoss<T>.Compute(Engine, Network.Detect(x, Network.EncodeQueries(ids, ends, training), training), target,
            _detectorOptions.FocalAlpha, _detectorOptions.FocalGamma);
    }

    // Phrases of earlier samples that this one does not name, until enough of all are negative.
    private List<string> WithNegatives(List<string> phrases, int positives)
    {
        var queries = new List<string>(phrases);
        var own = new HashSet<string>(phrases, StringComparer.Ordinal);
        var others = _seenPhrases.Where(p => !own.Contains(p)).ToList();
        for (int missing = _detectorOptions.MinNegativeQueries - (phrases.Count - positives); missing > 0 && others.Count > 0; missing--)
        {
            int pick = _random.Next(others.Count);
            queries.Add(others[pick]);
            others[pick] = others[others.Count - 1];
            others.RemoveAt(others.Count - 1);
        }
        return queries;
    }

    private void Remember(List<string> phrases)
    {
        foreach (string phrase in phrases)
        {
            if (!_seenSet.Add(phrase)) continue;
            if (_seenPhrases.Count < RememberedPhrases)
            {
                _seenPhrases.Add(phrase);
                continue;
            }
            int replaced = _random.Next(_seenPhrases.Count);
            _seenSet.Remove(_seenPhrases[replaced]);
            _seenPhrases[replaced] = phrase;
        }
    }

    // Phrases, and the boxes in fractions of the padded square with the phrases that name them.
    private (List<string> Phrases, OwlTarget Target) Supervision(string caption, IReadOnlyList<GroundingBox> boxes, double scaleX, double scaleY,
        Random? random)
    {
        if (boxes is null) throw new ArgumentNullException(nameof(boxes));
        var phrases = OwlQueries.Phrases(caption);
        var instances = new List<(double[] Corners, SortedSet<int> Queries)>();
        foreach (var box in boxes)
        {
            int query = phrases.IndexOf(OwlQueries.Canonical(box.Phrase));
            if (query < 0) throw new ArgumentException($"The box's phrase \"{box.Phrase}\" is not a phrase of the caption.", nameof(boxes));
            var corners = new[] { box.X1 / scaleX, box.Y1 / scaleY, box.X2 / scaleX, box.Y2 / scaleY };
            if (!(corners[0] >= 0 && corners[1] >= 0 && corners[2] <= 1 && corners[3] <= 1 && corners[0] < corners[2] && corners[1] < corners[3]))
                throw new ArgumentException($"The box of \"{box.Phrase}\" must have 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1.", nameof(boxes));
            instances.Add((corners, new SortedSet<int> { query }));
        }
        Merge(instances, random);
        return (phrases, new OwlTarget(
            instances.Select(i => new[]
            {
                (i.Corners[0] + i.Corners[2]) / 2, (i.Corners[1] + i.Corners[3]) / 2, i.Corners[2] - i.Corners[0], i.Corners[3] - i.Corners[1],
            }).ToArray(),
            instances.Select(i => i.Queries.ToArray()).ToArray()));
    }

    // Minderer et al. 2022, appendix A1.6: the two boxes that overlap most become one with both names, until none overlap enough.
    private void Merge(List<(double[] Corners, SortedSet<int> Queries)> instances, Random? random)
    {
        while (_detectorOptions.InstanceMergeIoU < 1)
        {
            int first = -1, second = -1;
            double most = _detectorOptions.InstanceMergeIoU;
            for (int i = 0; i < instances.Count; i++)
            {
                for (int j = i + 1; j < instances.Count; j++)
                {
                    double overlap = OwlExample.Overlap(instances[i].Corners, instances[j].Corners).IoU;
                    if (overlap >= most && (first < 0 || overlap > most)) (first, second, most) = (i, j, overlap);
                }
            }
            if (first < 0) return;
            var kept = random is not null && random.Next(2) == 1 ? instances[second].Corners : instances[first].Corners;
            instances[first].Queries.UnionWith(instances[second].Queries);
            instances[first] = (kept, instances[first].Queries);
            instances.RemoveAt(second);
        }
    }

    /// <summary><see cref="TrainGrounding"/> on a sample, which is how <c>AiModelBuilder.Build(samples)</c> trains these models.</summary>
    /// <returns>The loss of the step.</returns>
    public T Train(GroundingSample<T> sample)
    {
        if (sample is null) throw new ArgumentNullException(nameof(sample));
        return Step(sample.Image, sample.Caption, sample.Boxes);
    }

    /// <summary><see cref="EvaluateGroundingLoss"/> on a sample.</summary>
    public T EvaluateTrainingObjective(GroundingSample<T> sample)
    {
        if (sample is null) throw new ArgumentNullException(nameof(sample));
        return EvaluateGroundingLoss(sample.Image, sample.Caption, sample.Boxes);
    }

    /// <summary>The loss on an image, its caption and boxes, without training: no dropped patches or layers, no prompt
    /// templates, and no phrases of other samples.</summary>
    public T EvaluateGroundingLoss(Tensor<T> image, string caption, IReadOnlyList<GroundingBox> boxes)
    {
        ThrowIfDisposed();
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        var (square, scaleX, scaleY) = Prepare(image);
        var (phrases, target) = Supervision(caption, boxes, scaleX, scaleY, null);
        return Objective(phrases, target, training: false)(square, square)[0];
    }

    /// <summary>These detectors train on boxes with names, which a tensor target cannot carry.</summary>
    /// <exception cref="NotSupportedException">Always: use <see cref="TrainGrounding"/>.</exception>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
        => throw new NotSupportedException(
            $"{GetType().Name.Split('`')[0]} trains on an image, a caption and the boxes its phrases name: use TrainGrounding(image, caption, boxes), or AiModelBuilder.Build(samples) with GroundingSample.");

    /// <inheritdoc />
    /// <remarks>Every layer is sized at construction and <see cref="NeuralNetworkBase{T}.Layers"/> is not a chain.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    /// <inheritdoc/>
    protected override bool SupportsParameterMutation => true;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        string name = GetType().Name.Split('`')[0];
        return new ModelMetadata<T>
        {
            Name = name,
            Description = $"{name}: finds the objects that words or an example image describe (Minderer et al.).",
            FeatureCount = _detectorOptions.VisionDim,
            Complexity = _detectorOptions.VisionLayers + _detectorOptions.TextLayers,
        };
    }

    /// <summary>Pads an image in 0..1 to a square, resizes it and normalizes it with CLIP's mean and deviation.</summary>
    protected override Tensor<T> PreprocessImage(Tensor<T> image) => Network.Normalize(Prepare(image).Square);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(OpenVocabularyDetectorBase<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed)
            return;
        _disposed = true;
        base.Dispose(disposing);
    }
}
