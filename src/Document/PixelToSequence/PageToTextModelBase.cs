using AiDotNet.Document.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.Document.PixelToSequence;

/// <summary>
/// A model that reads a page image and writes text about it: building and loading the network, the training loss, writing word
/// piece by word piece, and running exported graphs.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <c>Predict</c> gives the scores of the first word piece, <c>[pages, 1, vocabulary]</c>; <see cref="GenerateTokens"/> and the text
/// methods write whole texts. Train on pages <c>[N, C, H, W]</c> and word piece ids <c>[N, L]</c>. A target with one value per score,
/// such as a distribution from a teacher model, trains the first word piece only.
/// </para>
/// <para><b>For Beginners:</b> The model looks at a page once and then writes one piece of a word after another, each time choosing
/// what fits best after what it has already written.</para>
/// </remarks>
public abstract partial class PageToTextModelBase<T> : DocumentNeuralNetworkBase<T>, IDocumentQA<T>
{
    private bool _layersBuilt;

    /// <summary>Passes the architecture and loss on.</summary>
    protected PageToTextModelBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T>? lossFunction, double maxGradNorm)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), maxGradNorm)
    {
    }

    /// <summary>One written word piece: its id, its probability and its score.</summary>
    private protected sealed record WrittenToken(int Id, T Probability, double Score);

    private protected abstract bool RunsLayers { get; }

    private protected abstract ITokenizer? TextTokenizer { get; }

    /// <summary>Folder of a checkpoint to start from, or null.</summary>
    private protected abstract string? CheckpointPath { get; }

    /// <summary>Word pieces the decoder scores.</summary>
    private protected abstract int WordPieces { get; }

    /// <summary>Id every text starts with.</summary>
    private protected abstract int StartToken { get; }

    /// <summary>Id that ends a text.</summary>
    private protected abstract int EndToken { get; }

    /// <summary>Most tokens the decoder can read, or null if it has no limit.</summary>
    private protected virtual int? LongestText => null;

    /// <summary>Ids the model must not write.</summary>
    private protected virtual IReadOnlyList<int> NeverWritten => Array.Empty<int>();

    /// <summary>Weight of the squared log normalizer in the loss.</summary>
    private protected virtual double NormalizerWeight => 0;

    /// <summary>A new network with random weights; it is also an <see cref="IPageToTextNetwork{T}"/>.</summary>
    private protected abstract LayerBase<T> CreateNetwork();

    /// <summary>Where a checkpoint numbers its layers, how many this model has, and the option that sets it.</summary>
    private protected abstract IEnumerable<(string Name, int Count, string Option)> CheckpointDepths { get; }

    /// <summary>Splits training texts <c>[N, L]</c> into what the decoder reads, the ids it should write next (0 where they do not
    /// count) and 1 where they count.</summary>
    private protected abstract (Tensor<T> Read, Tensor<T> Next, Tensor<T> Counted) SplitTexts(Tensor<T> texts);

    /// <inheritdoc/>
    public override DocumentType SupportedDocumentTypes => DocumentType.All;

    /// <inheritdoc/>
    public override bool RequiresOCR => false;

    /// <inheritdoc/>
    public abstract int ExpectedImageSize { get; }

    /// <inheritdoc/>
    protected override bool SupportsParameterMutation => RunsLayers;

    /// <inheritdoc/>
    protected override string? TrainingUnavailableReason => RunsLayers ? null : OnnxTrainingUnavailableReason;

    #region Network

    private protected ITokenizer? ResolveTokenizer(ITokenizer? tokenizer) =>
        tokenizer ?? (CheckpointFolder() is { } folder ? AutoTokenizer.FromPretrained(folder) : null);

    private string? CheckpointFolder()
    {
        if (CheckpointPath is not { Length: > 0 } folder) return null;
        if (!Directory.Exists(folder))
            throw new DirectoryNotFoundException($"PretrainedModelPath '{folder}' is not a folder. Download the checkpoint you want to use and pass its folder.");
        return folder;
    }

    /// <summary>Copies what the document base keeps itself from the options.</summary>
    private protected abstract void Configure();

    // Layers are built on first use, so that reading a model's metadata does not allocate a billion weights.
    private protected void StartNative()
    {
        Configure();
        string? folder = CheckpointFolder();
        if (folder is null && Architecture.Layers is not { Count: > 0 }) return;
        BuildLayers();
        if (folder is null) return;
        _ = Network;   // Custom layers cannot load a checkpoint.
        using var file = TorchCheckpointFile.OpenDirectory(folder);
        foreach (var (name, expected, option) in CheckpointDepths)
        {
            int stored = 0;
            while (file.Names.Any(tensor => tensor.StartsWith($"{name}.{stored}.", StringComparison.Ordinal))) stored++;
            if (stored == 0) throw new InvalidDataException($"'{folder}' does not hold a checkpoint of this model: it has no tensor '{name}.0'.");
            if (stored != expected) throw new InvalidDataException($"The checkpoint has {stored} layers under '{name}'; set {option} to {stored}.");
        }
        LoadTorchWeights(file);
    }

    // A file is one graph that takes the page and the text so far; a folder holds Optimum's export in two graphs.
    private protected void StartOnnx(string path)
    {
        Configure();
        if (string.IsNullOrWhiteSpace(path)) throw new ArgumentNullException(nameof(path));
        if (Directory.Exists(path))
        {
            OnnxEncoder = new OnnxModel<T>(Path.Combine(path, "encoder_model.onnx"));
            OnnxDecoder = new OnnxModel<T>(Path.Combine(path, "decoder_model.onnx"));
        }
        else if (File.Exists(path)) OnnxModel = new OnnxModel<T>(path);
        else throw new FileNotFoundException($"ONNX model not found: {path}", path);
    }

    /// <summary>Loads weights stored under the names of the model's Hugging Face class.</summary>
    internal void LoadTorchWeights(TorchTensorSource source) => Network.LoadTorchWeights(source);

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (!RunsLayers) return;
        if (Architecture.Layers is { Count: > 0 })
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
            return;
        }
        Layers.Add(LayerGraphContract.FromExternalInput(CreateNetwork()));
    }

    private void BuildLayers()
    {
        if (!RunsLayers || _layersBuilt) return;
        BuildFromConstructionSequence(InitializeLayers);
        _layersBuilt = true;
        InvalidateParameterCountCache();
    }

    /// <inheritdoc/>
    protected override void EnsureParametersReady() => BuildLayers();

    private IPageToTextNetwork<T>? OwnNetwork
    {
        get
        {
            BuildLayers();
            return Layers.Count > 0 ? Layers[0] as IPageToTextNetwork<T> : null;
        }
    }

    private IPageToTextNetwork<T> Network => OwnNetwork ?? throw new NotSupportedException(
        $"This {ModelName} was built from custom layers, so it has no decoder of its own to write text or load a checkpoint into.");

    private protected string ModelName => GetType().Name.Split('`')[0];

    private Tensor<T> Starts(int batch) => Tensor<T>.CreateDefault(new[] { batch, 1 }, NumOps.FromDouble(StartToken));

    /// <inheritdoc/>
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank != 4 ? null : new[]
    {
        new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
        new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(1)),
        new OutputAxisContract(TensorAxis.Classes, AxisRelation.Fixed(WordPieces)),
    };

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        var pages = PreprocessDocument(input);
        if (!RunsLayers) return OpenGraph(pages)(Starts(pages.Shape[0]));
        BuildLayers();
        return Forward(pages);
    }

    /// <summary>The page as training sees it.</summary>
    private protected virtual Tensor<T> PrepareTrainingPages(Tensor<T> input) => PreprocessDocument(input);

    /// <inheritdoc/>
    protected override Tensor<T> PrepareInputForTraining(Tensor<T> input)
    {
        BuildLayers();
        return PrepareTrainingPages(input);
    }

    /// <inheritdoc/>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var pages = RunsLayers ? PreprocessDocument(input) : input;
        if (!RunsLayers || OwnNetwork is not { } network) return base.GetNamedLayerActivations(pages);
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var memory = network.Encode(pages);
        return new Dictionary<string, Tensor<T>>
        {
            ["encoder"] = memory,
            ["output"] = network.Decode(Starts(memory.Shape[0]), memory),
        };
    }

    #endregion

    #region Training

    /// <inheritdoc/>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (OwnNetwork is not { } network) return null;
        var pages = PrepareTrainingPages(input);
        int batch = pages.Shape[0], vocabulary = network.VocabularySize;
        if (target.Length == (long)batch * vocabulary && target.Shape[target.Rank - 1] == vocabulary)
        {
            return Objective(Engine.Reshape(target, new[] { batch, vocabulary }), (memory, scores) =>
            {
                var first = Engine.Reshape(network.Decode(Starts(batch), memory), new[] { batch, vocabulary });
                return UsesPublishedLoss ? SoftTargetCrossEntropy(first, scores, 1.0 / batch) : LossFunction.ComputeTapeLoss(first, scores);
            });
        }

        int length = target.Length / batch;
        if (length == 0 || target.Length % batch != 0)
            throw new ArgumentException($"Expected word piece ids [{batch}, L]; got [{string.Join(", ", target.Shape.ToArray())}].", nameof(target));
        if (length > MaxSequenceLength)
            throw new ArgumentException($"The texts have {length} word pieces; MaxSequenceLength is {MaxSequenceLength}.", nameof(target));
        int largest = TokenIds(target, id => id).Max();
        if (largest >= vocabulary) throw new ArgumentException($"Word piece id {largest} is outside the vocabulary of {vocabulary}.", nameof(target));
        var texts = Engine.Reshape(target, new[] { batch, length });
        CheckTexts(texts);
        return Objective(texts, (memory, labels) => TextLoss(network, memory, labels));

        Training.TrainingObjective<T>[] Objective(Tensor<T> labels, Func<Tensor<T>, Tensor<T>, Tensor<T>> loss) => new[]
        {
            new Training.TrainingObjective<T>(new[] { pages, labels }, data => loss(network.Encode(data[0]), data[1])),
        };
    }

    /// <summary>Refuses training texts <c>[N, L]</c> this model cannot read.</summary>
    private protected virtual void CheckTexts(Tensor<T> texts)
    {
    }

    private bool UsesPublishedLoss => LossFunction is CrossEntropyWithLogitsLoss<T>;

    // Tensor operations only: a compiled step replays them on the next batch.
    private Tensor<T> TextLoss(IPageToTextNetwork<T> network, Tensor<T> memory, Tensor<T> labels)
    {
        var (read, next, known) = SplitTexts(labels);
        int rows = next.Length;
        var scores = Engine.Reshape(network.Decode(read, memory), new[] { rows, network.VocabularySize });
        var flat = Engine.Reshape(next, new[] { rows });
        var counted = Engine.Reshape(known, new[] { rows });
        if (!UsesPublishedLoss)
            return LossFunction.ComputeTapeLoss(scores, Engine.TensorSubtract(flat, Engine.TensorMultiplyScalar(Engine.ScalarMinusTensor(NumOps.One, counted), NumOps.FromDouble(100))));

        var logProbability = Engine.TensorGatherClassValues(Engine.TensorLogSoftmax(scores, axis: 1), flat);
        var loss = Engine.TensorNegate(logProbability);
        if (NormalizerWeight > 0)
        {
            var normalizer = Engine.TensorSubtract(Engine.TensorGatherClassValues(scores, flat), logProbability);   // log Σ exp(scores)
            loss = Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(Engine.TensorMultiply(normalizer, normalizer), NumOps.FromDouble(NormalizerWeight)));
        }
        var count = Engine.TensorClampMin(Engine.ReduceSum(counted, new[] { 0 }, keepDims: false), NumOps.One);
        return Engine.TensorDivide(Engine.ReduceSum(Engine.TensorMultiply(loss, counted), new[] { 0 }, keepDims: false), count);
    }

    #endregion

    #region Text

    private protected ITokenizer RequireTokenizer() => TextTokenizer ?? throw new InvalidOperationException(
        $"{ModelName} has no tokenizer, so it cannot read or write text. Pass one, or set PretrainedModelPath to a checkpoint folder that holds one.");

    /// <summary>The word pieces of a text, without start and end.</summary>
    private protected virtual IEnumerable<int> Pieces(string text) => RequireTokenizer()
        .Encode(text ?? throw new ArgumentNullException(nameof(text)), new EncodingOptions { AddSpecialTokens = false }).TokenIds;

    /// <summary>The text of written word pieces.</summary>
    private protected virtual string TextOf(IReadOnlyList<int> ids) => RequireTokenizer().Decode(ids.ToList(), skipSpecialTokens: true).Trim();

    /// <summary>What the decoder reads before it writes.</summary>
    private protected virtual IEnumerable<int> Opening(IReadOnlyList<int> prompt) => prompt.Prepend(StartToken);

    /// <summary>Given each written token's score in turn, whether to stop; null writes until the end token.</summary>
    private protected virtual Func<double, bool>? StopRule() => null;

    /// <summary>What to keep of a text; <paramref name="ended"/> says whether the model wrote the end token.</summary>
    private protected virtual IReadOnlyList<WrittenToken> Keep(IReadOnlyList<WrittenToken> written, bool ended) => written;

    /// <summary>Writes about one page: the word piece ids, without the end token.</summary>
    /// <param name="documentImage">A page <c>[C, H, W]</c> or <c>[1, C, H, W]</c>.</param>
    /// <param name="prompt">Word pieces the text starts with; they are not repeated in the result.</param>
    /// <param name="maxLength">Most word pieces to write; null uses the options' <c>MaxSequenceLength</c>.</param>
    /// <param name="temperature">0 takes the likeliest word piece each time; higher values draw more freely.</param>
    public IReadOnlyList<int> GenerateTokens(Tensor<T> documentImage, IReadOnlyList<int>? prompt = null, int? maxLength = null, double temperature = 0.0) =>
        Generate(documentImage, prompt ?? Array.Empty<int>(), maxLength ?? MaxSequenceLength, temperature).Select(token => token.Id).ToList();

    private IReadOnlyList<WrittenToken> Generate(Tensor<T> image, IReadOnlyList<int> prompt, int maxLength, double temperature)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        ValidateImageShape(image);
        if (image.Rank == 4 && image.Shape[0] != 1) throw new ArgumentException($"Pass one page at a time; got {image.Shape[0]}.", nameof(image));
        if (maxLength <= 0) throw new ArgumentOutOfRangeException(nameof(maxLength), maxLength, "Use a positive number.");
        if (!(temperature >= 0) || double.IsInfinity(temperature)) throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "Use 0 or more.");
        int vocabulary = WordPieces;
        foreach (int id in prompt)
            if (id < 0 || id >= vocabulary) throw new ArgumentException($"Word piece id {id} is outside the vocabulary of {vocabulary}.", nameof(prompt));
        var read = Opening(prompt).ToList();
        int longest = LongestText ?? int.MaxValue;
        if (read.Count >= longest) throw new ArgumentException($"The prompt has {read.Count} word pieces; the text can have {longest} with it.", nameof(prompt));

        SetTrainingMode(false);
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var pages = PreprocessDocument(image);
        Func<Tensor<T>> next;   // Scores [1, L, vocabulary] of what follows the text so far.
        if (RunsLayers)
        {
            var network = Network;
            var state = network.StartDecoding(network.Encode(pages));
            next = () => network.Step(Row(read.Skip(state.Length).ToArray()), state);
        }
        else
        {
            var graph = OpenGraph(pages);
            next = () => graph(Row(read.ToArray()));
        }

        Tensor<T>? forbidden = null;
        if (NeverWritten.Count > 0)
        {
            var penalties = new double[vocabulary];
            foreach (int id in NeverWritten) penalties[id] = -1e9;
            forbidden = new Tensor<double>(penalties, new[] { 1, vocabulary }).Cast<T>();
        }

        var stop = StopRule();
        var written = new List<WrittenToken>();
        T scale = NumOps.FromDouble(temperature);
        bool ended = false;
        while (written.Count < maxLength && read.Count < longest)
        {
            var scores = next();
            var last = Engine.Reshape(Engine.TensorSlice(scores, new[] { 0, scores.Shape[1] - 1, 0 }, new[] { 1, 1, vocabulary }), new[] { 1, vocabulary });
            if (forbidden is not null) last = Engine.TensorAdd(last, forbidden);
            var (tokens, probabilities) = temperature > 0
                ? DocumentTensorOps.SampleWithProbabilities(Engine, last, scale, RandomHelper.Shared.Next())
                : DocumentTensorOps.GreedyWithProbabilities(Engine, last);
            int token = tokens[0];
            ended = token == EndToken;
            if (ended) break;
            var piece = new WrittenToken(token, probabilities.ToArray()[0], NumOps.ToDouble(last[0, token]));
            written.Add(piece);
            read.Add(token);
            if (stop is not null && stop(piece.Score)) break;
        }
        return Keep(written, ended);

        static Tensor<T> Row(int[] ids) => new Tensor<int>(ids, new[] { 1, ids.Length }).Cast<T>();
    }

    // The text, and the mean probability of its word pieces.
    private protected (string Text, T Confidence) Write(Tensor<T> image, IReadOnlyList<int> prompt, int maxLength, double temperature)
    {
        RequireTokenizer();
        var written = Generate(image, prompt, maxLength, temperature);
        return (TextOf(written.Select(token => token.Id).ToList()),
            DocumentTensorOps.Mean(Engine, written.Select(token => token.Probability).ToArray()));
    }

    private protected DocumentQAResult<T> Answer(string question, Func<(string Text, T Confidence)> write)
    {
        var watch = System.Diagnostics.Stopwatch.StartNew();
        RequireTokenizer();
        var (answer, confidence) = write();
        return new DocumentQAResult<T>
        {
            Answer = answer.Length > 0 ? answer : DocumentQAResult<T>.NoAnswerSentinel,
            Confidence = answer.Length > 0 ? confidence : NumOps.Zero,
            Question = question,
            ProcessingTimeMs = watch.Elapsed.TotalMilliseconds,
        };
    }

    /// <inheritdoc/>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question) =>
        AnswerQuestion(documentImage, question, MaxSequenceLength, 0.0);

    /// <inheritdoc/>
    public abstract DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question, int maxAnswerLength, double temperature = 0.0);

    /// <inheritdoc/>
    public IEnumerable<DocumentQAResult<T>> AnswerQuestions(Tensor<T> documentImage, IEnumerable<string> questions)
    {
        if (questions is null) throw new ArgumentNullException(nameof(questions));
        foreach (string question in questions) yield return AnswerQuestion(documentImage, question);
    }

    /// <inheritdoc/>
    /// <remarks>Each prompt is asked as a question, word for word.</remarks>
    public virtual Dictionary<string, DocumentQAResult<T>> ExtractFields(Tensor<T> documentImage, IEnumerable<string> fieldPrompts)
    {
        if (fieldPrompts is null) throw new ArgumentNullException(nameof(fieldPrompts));
        var fields = new Dictionary<string, DocumentQAResult<T>>();
        foreach (string prompt in fieldPrompts) fields[prompt] = AnswerQuestion(documentImage, prompt);
        return fields;
    }

    #endregion

    #region Pages

    private protected Tensor<T> InColor(Tensor<T> pages) => pages.Shape[1] == 1
        ? Engine.TensorConcatenate(new[] { pages, pages, pages }, 1) : pages;

    /// <inheritdoc/>
    protected override Tensor<T> ApplyDefaultPostprocessing(Tensor<T> modelOutput) => modelOutput;

    /// <inheritdoc/>
    public void ValidateInputShape(Tensor<T> documentImage) => ValidateImageShape(documentImage);

    /// <summary>The encoder's output, <c>[pages, positions, hidden]</c>.</summary>
    /// <param name="documentImage">Pages <c>[C, H, W]</c> or <c>[N, C, H, W]</c>.</param>
    public Tensor<T> EncodeDocument(Tensor<T> documentImage)
    {
        ValidateImageShape(documentImage);
        SetTrainingMode(false);
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var pages = PreprocessDocument(documentImage);
        if (RunsLayers) return Network.Encode(pages);
        return OnnxEncoder is null
            ? throw new NotSupportedException(
                "A single ONNX graph gives only the text scores. Pass a folder with encoder_model.onnx and decoder_model.onnx to read the encoder's output.")
            : EncodeWithGraph(OnnxEncoder, pages);
    }

    /// <summary>
    /// Resizes a [batch, channels, height, width] image as the reference processor does:
    /// <c>torch.nn.functional.interpolate(mode="bilinear", align_corners=False, antialias=True)</c>.
    /// </summary>
    /// <remarks>
    /// Without shrinking, the antialiased weights are plain bilinear ones, so the engine's interpolation runs. When either
    /// axis shrinks, each axis is filtered separately by its weight matrix (two MatMuls); without the antialias filter a
    /// downscaled page reads only the two source pixels nearest each output and aliases thin strokes away.
    /// </remarks>
    internal static Tensor<T> ResizeBilinearAntialiased(Tensor<T> image, int targetHeight, int targetWidth)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        int height = image.Shape[2], width = image.Shape[3];
        if (targetHeight >= height && targetWidth >= width)
            return engine.Interpolate(image, new[] { targetHeight, targetWidth }, InterpolateMode.Bilinear, alignCorners: false);
        return Resize(image, targetHeight, targetWidth, 1.0, x => x < 1.0 ? 1.0 - x : 0.0);
    }

    /// <summary>Resizes a [batch, channels, height, width] image as Pillow's bicubic filter does (a = -0.5, antialiased), without its
    /// rounding to bytes.</summary>
    internal static Tensor<T> ResizeBicubic(Tensor<T> image, int targetHeight, int targetWidth) =>
        image.Shape[2] == targetHeight && image.Shape[3] == targetWidth ? image : Resize(image, targetHeight, targetWidth, 2.0,
            x => x < 1.0 ? (((1.5 * x) - 2.5) * x * x) + 1.0 : x < 2.0 ? (((((x - 5.0) * x) + 8.0) * x) - 4.0) * -0.5 : 0.0);

    // Each axis separately, with a filter given by its value at a distance and the distance from which it is zero.
    private static Tensor<T> Resize(Tensor<T> image, int targetHeight, int targetWidth, double radius, Func<double, double> filter)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        int batch = image.Shape[0], channels = image.Shape[1], height = image.Shape[2], width = image.Shape[3];
        // Height: [B, C, H, W] -> [H, B*C*W], resampled along the first axis, and back.
        var heightFirst = engine.Reshape(engine.TensorPermute(image, new[] { 2, 0, 1, 3 }),
            new[] { height, batch * channels * width });
        var rows = ResampleLeadingAxis(engine, heightFirst, targetHeight, height, radius, filter);
        var x = engine.TensorPermute(engine.Reshape(rows, new[] { targetHeight, batch, channels, width }),
            new[] { 1, 2, 0, 3 });

        // Width: [B*C*H', W] -> [W, B*C*H'], resampled along the first axis, and back.
        var flat = engine.Reshape(x, new[] { batch * channels * targetHeight, width });
        var columns = engine.TensorTranspose(
            ResampleLeadingAxis(engine, engine.TensorTranspose(flat), targetWidth, width, radius, filter));
        return engine.Reshape(columns, new[] { batch, channels, targetHeight, targetWidth });
    }

    /// <summary>
    /// Resamples the first axis of <paramref name="data"/> (<c>[inputs, M]</c> to <c>[outputs, M]</c>) with the antialiased
    /// weights that PyTorch (ATen <c>_compute_indices_weights_aa</c>, align_corners = False) and Pillow share.
    /// </summary>
    /// <remarks>
    /// scale = inputs / outputs; output i is centred on source coordinate scale·(i + 0.5); the filter reaches
    /// radius times scale when shrinking and radius otherwise; taps are the source pixels whose centres fall within the support, each
    /// weighted by the filter at (pixel centre − centre) / max(scale, 1), and normalised to sum to one. The weights are
    /// built in double and rounded to T once. Each output reads only its own taps (bounded support, as ATen does): a
    /// dense [outputs, inputs] weight matrix overflowed its length for a 65536-pixel axis and grew quadratically.
    /// </remarks>
    private static Tensor<T> ResampleLeadingAxis(AiDotNet.Tensors.Engines.IEngine engine, Tensor<T> data, int outputs, int inputs,
        double radius, Func<double, double> filter)
    {
        double scale = inputs / (double)outputs;
        double support = radius * Math.Max(scale, 1.0);
        double inverseScale = scale >= 1.0 ? 1.0 / scale : 1.0;

        int taps = 1;
        for (int i = 0; i < outputs; i++)
        {
            double center = scale * (i + 0.5);
            int first = Math.Max((int)(center - support + 0.5), 0);
            int end = Math.Min((int)(center + support + 0.5), inputs);
            taps = Math.Max(taps, end - first);
        }

        long slots = (long)outputs * taps;
        long gathered = slots * data.Shape[1];
        if (slots > int.MaxValue || gathered > int.MaxValue)
            throw new ArgumentException(
                $"Resampling an axis of {inputs} to {outputs} pixels needs {gathered} gathered values, more than one tensor holds.");

        var indices = new int[slots];
        var weights = new double[slots];
        for (int i = 0; i < outputs; i++)
        {
            double center = scale * (i + 0.5);
            int first = Math.Max((int)(center - support + 0.5), 0);
            int end = Math.Min((int)(center + support + 0.5), inputs);
            double total = 0.0;
            int slot = i * taps;
            for (int j = first; j < end; j++)
            {
                double distance = Math.Abs((j - center + 0.5) * inverseScale);
                double w = filter(distance);
                indices[slot + j - first] = j;
                weights[slot + j - first] = w;
                total += w;
            }

            // Unused taps point at a valid row with weight zero. A zero total means the row covers no
            // input; it stays zero.
            for (int k = end - first; k < taps; k++)
                indices[slot + k] = Math.Min(Math.Max(first, 0), inputs - 1);
            if (total > 0.0)
            {
                for (int k = 0; k < end - first; k++)
                    weights[slot + k] /= total;
            }
        }

        int width = data.Shape[1];
        var picked = engine.Reshape(
            engine.TensorIndexSelect(data, new Tensor<int>(indices, new[] { (int)slots }), 0),
            new[] { outputs, taps, width });
        var tapWeights = engine.TensorBroadcastTo(
            new Tensor<double>(weights, new[] { outputs, taps, 1 }).Cast<T>(), new[] { outputs, taps, width });
        return engine.ReduceSum(engine.TensorMultiply(picked, tapWeights), new[] { 1 }, keepDims: false);
    }

    #endregion

    #region ONNX

    /// <summary>The encoder graph's output for prepared pages.</summary>
    private protected abstract Tensor<T> EncodeWithGraph(OnnxModel<T> encoder, Tensor<T> pages);

    /// <summary>A function that scores what follows tokens <c>[N, L]</c>, given prepared pages.</summary>
    private protected abstract Func<Tensor<T>, Tensor<T>> OpenGraph(Tensor<T> pages);

    private protected OnnxModel<T> TextGraph => OnnxDecoder ?? OnnxModel ?? throw new InvalidOperationException("No ONNX graph is loaded.");

    // Runs a graph; feed gives each input by name, or null for a name the model does not know.
    private protected Tensor<T> Run(OnnxModel<T> graph, string output, Func<string, Tensor<T>?> feed)
    {
        var inputs = new Dictionary<string, Tensor<T>>();
        foreach (var input in graph.Metadata.Inputs)
            inputs[input.Name] = feed(input.Name) ?? throw new NotSupportedException(
                $"The ONNX graph asks for the input '{input.Name}', which an export of {ModelName} does not have.");
        var outputs = graph.Run(inputs);
        return outputs.TryGetValue(output, out var named) ? named : outputs.Values.First();
    }

    private protected static Tensor<T> OnesLike(Tensor<T> tokens) =>
        Tensor<T>.CreateDefault(tokens.Shape.ToArray(), MathHelper.GetNumericOperations<T>().One);

    #endregion

    // A model whose layers do not exist yet has nothing to save.
    private protected byte[] SaveBuiltModel() => RunsLayers && !_layersBuilt ? Array.Empty<byte>() : SafeSerialize();

    /// <inheritdoc/>
    public abstract string GetModelSummary();
}
