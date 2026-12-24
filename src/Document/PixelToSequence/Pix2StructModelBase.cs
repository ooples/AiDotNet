using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Document.Interfaces;
using AiDotNet.Document.Options;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.Document.PixelToSequence;

/// <summary>
/// The network, training step and text generation of Pix2Struct (Lee et al. 2023), shared by the models that are published as
/// Pix2Struct checkpoints.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A page is standardized, scaled to the largest grid of patches the model may read, and encoded; the decoder writes text one word
/// piece at a time. <c>Predict</c> gives the scores of the first word piece, <c>[pages, 1, vocabulary]</c>;
/// <see cref="GenerateTokens"/> and the text methods write whole answers. A question is drawn above the page, because the network
/// has no other text input.
/// </para>
/// <para>
/// Train on pages <c>[N, C, H, W]</c> and word piece ids <c>[N, L]</c> from <see cref="EncodeTargets"/>; ids of 0 and below do not
/// count. The loss is the cross-entropy of each word piece given the page and the ones before it, plus
/// <see cref="Pix2StructFamilyOptions.ZLoss"/> times the squared log normalizer. A target with one value per score, such as a
/// distribution from a teacher model, trains the first word piece only.
/// </para>
/// <para><b>For Beginners:</b> The model looks at a page and writes about it. With a downloaded checkpoint, call
/// <c>AnswerQuestion</c>; to teach it your own task, train it on pages and the texts it should write.</para>
/// </remarks>
public abstract partial class Pix2StructModelBase<T> : DocumentNeuralNetworkBase<T>, IDocumentQA<T>
{
    /// <summary>Id that pads texts and starts every decoded text.</summary>
    private const int StartToken = 0;

    /// <summary>Id that ends a text.</summary>
    private const int EndToken = 1;

    private bool _layersBuilt;

    /// <summary>Passes the architecture and loss on.</summary>
    protected Pix2StructModelBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T>? lossFunction, double maxGradNorm)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), maxGradNorm)
    {
    }

    private protected abstract Pix2StructFamilyOptions Settings { get; }

    private protected abstract bool RunsLayers { get; }

    private protected abstract ITokenizer? TextTokenizer { get; }

    /// <inheritdoc/>
    public override DocumentType SupportedDocumentTypes => DocumentType.All;

    /// <inheritdoc/>
    public override bool RequiresOCR => false;

    /// <inheritdoc/>
    /// <remarks>Pages of any size and shape work; this is the side of the square page that needs no scaling.</remarks>
    public int ExpectedImageSize => (int)Math.Sqrt(Settings.MaxPatches) * Settings.PatchSize;

    /// <summary>Patches a page is scaled to.</summary>
    public int MaxPatches => Settings.MaxPatches;

    /// <inheritdoc/>
    protected override bool SupportsParameterMutation => RunsLayers;

    /// <inheritdoc/>
    protected override string? TrainingUnavailableReason => RunsLayers ? null : OnnxTrainingUnavailableReason;

    #region Network

    private protected void Configure()
    {
        ImageSize = ExpectedImageSize;
        MaxSequenceLength = Settings.MaxSequenceLength;
    }

    /// <summary>The checkpoint folder of the options, or null.</summary>
    private protected static string? CheckpointFolder(Pix2StructFamilyOptions options)
    {
        if (options.PretrainedModelPath is not { Length: > 0 } folder) return null;
        if (!Directory.Exists(folder))
            throw new DirectoryNotFoundException($"PretrainedModelPath '{folder}' is not a folder. Download the checkpoint you want to use and pass its folder.");
        return folder;
    }

    private protected ITokenizer? ResolveTokenizer(ITokenizer? tokenizer) =>
        tokenizer ?? (CheckpointFolder(Settings) is { } folder ? AutoTokenizer.FromPretrained(folder) : null);

    // Layers are built on first use, so that reading a model's metadata does not allocate a billion weights.
    private protected void StartNative()
    {
        Configure();
        string? folder = CheckpointFolder(Settings);
        if (folder is null && Architecture.Layers is not { Count: > 0 }) return;
        BuildLayers();
        if (folder is null) return;
        _ = Network;   // Custom layers cannot load a checkpoint.
        using var file = TorchCheckpointFile.OpenDirectory(folder);
        Check("encoder.encoder.layer", Settings.NumEncoderLayers, nameof(Settings.NumEncoderLayers));
        Check("decoder.layer", Settings.NumDecoderLayers, nameof(Settings.NumDecoderLayers));
        LoadTorchWeights(file);

        void Check(string name, int expected, string option)
        {
            int stored = 0;
            while (file.Names.Any(tensor => tensor.StartsWith($"{name}.{stored}.", StringComparison.Ordinal))) stored++;
            if (stored == 0) throw new InvalidDataException($"'{folder}' does not hold a Pix2Struct checkpoint: it has no tensor '{name}.0'.");
            if (stored != expected) throw new InvalidDataException($"The checkpoint has {stored} layers under '{name}'; set {option} to {stored}.");
        }
    }

    // A file is one graph that takes the patches and the text so far; a folder holds Optimum's export in two graphs.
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

    /// <summary>Loads weights stored under the names of Hugging Face's <c>Pix2StructForConditionalGeneration</c>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source) => Network.LoadTorchWeights(source);

    private protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        var o = Settings;
        return new AdafactorOptimizer<T, Tensor<T>, Tensor<T>>(this, new AdafactorOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            UseRelativeStepSize = false,
            MultiplyByParameterScale = true,
            InitialLearningRate = o.LearningRate,
            LearningRateScheduler = new LinearWarmupScheduler(o.LearningRate, o.WarmupSteps, o.TrainingSteps, 0.0, LinearWarmupScheduler.DecayMode.Cosine, 0.0),
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            WeightDecay = o.WeightDecay,
            ScaleWeightDecayByStepSize = false,
            MinimumDimensionToFactor = 128,
            EnableGradientClipping = o.MaxGradNorm > 0,
            MaxGradientNorm = o.MaxGradNorm > 0 ? o.MaxGradNorm : 1.0,
        });
    }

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
        var o = Settings;
        Layers.Add(LayerGraphContract.FromExternalInput(new Pix2StructTransformerLayer<T>(o.Channels, o.PatchSize, o.MaxPositions, o.HiddenDim,
            o.FeedForwardDim, o.KeyValueDim, o.NumHeads, o.NumEncoderLayers, o.NumDecoderLayers, o.VocabSize, o.RelativeAttentionBuckets,
            o.RelativeAttentionMaxDistance, o.LayerNormEpsilon, o.DropoutRate)));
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

    private Pix2StructTransformerLayer<T>? OwnNetwork
    {
        get
        {
            BuildLayers();
            return Layers.Count > 0 ? Layers[0] as Pix2StructTransformerLayer<T> : null;
        }
    }

    private Pix2StructTransformerLayer<T> Network => OwnNetwork ?? throw new NotSupportedException(
        $"This {GetType().Name} was built from custom layers, so it has no decoder of its own to write text or load a checkpoint into.");

    /// <inheritdoc/>
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank != 4 ? null : new[]
    {
        new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
        new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(1)),
        new OutputAxisContract(TensorAxis.Classes, AxisRelation.Fixed(Settings.VocabSize)),
    };

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        var pages = PreprocessDocument(input);
        if (!RunsLayers) return GraphScores(EncodeForGraph(pages), new Tensor<T>(new[] { pages.Shape[0], 1 }));
        BuildLayers();
        return Forward(pages);
    }

    /// <inheritdoc/>
    protected override Tensor<T> PrepareInputForTraining(Tensor<T> input)
    {
        BuildLayers();
        return PreprocessDocument(input);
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
            ["output"] = network.Decode(new Tensor<T>(new[] { memory.Shape[0], 1 }), memory),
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
        var pages = PreprocessDocument(input);
        int batch = pages.Shape[0], vocabulary = network.VocabularySize;
        if (target.Length == (long)batch * vocabulary && target.Shape[target.Rank - 1] == vocabulary)
        {
            return Objective(Engine.Reshape(target, new[] { batch, vocabulary }), (memory, scores) =>
            {
                var first = Engine.Reshape(network.Decode(new Tensor<T>(new[] { batch, 1 }), memory), new[] { batch, vocabulary });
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
        return Objective(Engine.Reshape(target, new[] { batch, length }), (memory, labels) => TextLoss(network, memory, labels));

        Training.TrainingObjective<T>[] Objective(Tensor<T> labels, Func<Tensor<T>, Tensor<T>, Tensor<T>> loss) => new[]
        {
            new Training.TrainingObjective<T>(new[] { pages, labels }, data => loss(network.Encode(data[0]), data[1])),
        };
    }

    private bool UsesPublishedLoss => LossFunction is CrossEntropyWithLogitsLoss<T>;

    // Tensor operations only: a compiled step replays them on the next batch.
    private Tensor<T> TextLoss(Pix2StructTransformerLayer<T> network, Tensor<T> memory, Tensor<T> labels)
    {
        int batch = labels.Shape[0], length = labels.Shape[1], rows = batch * length;
        var known = Engine.TensorGreaterThan(labels, NumOps.FromDouble(0.5));   // Id 0 is padding.
        var ids = Engine.TensorMultiply(Engine.TensorMax(labels, NumOps.Zero), known);
        var read = new Tensor<T>(new[] { batch, 1 });   // The start token, then every word piece but the last.
        if (length > 1) read = Engine.TensorConcatenate(new[] { read, Engine.TensorSlice(ids, new[] { 0, 0 }, new[] { batch, length - 1 }) }, 1);
        var scores = Engine.Reshape(network.Decode(read, memory), new[] { rows, network.VocabularySize });
        var flat = Engine.Reshape(ids, new[] { rows });
        var counted = Engine.Reshape(known, new[] { rows });
        if (!UsesPublishedLoss)
            return LossFunction.ComputeTapeLoss(scores, Engine.TensorSubtract(flat, Engine.TensorMultiplyScalar(Engine.ScalarMinusTensor(NumOps.One, counted), NumOps.FromDouble(100))));

        var logProbability = Engine.TensorGatherClassValues(Engine.TensorLogSoftmax(scores, axis: 1), flat);
        var loss = Engine.TensorNegate(logProbability);
        if (Settings.ZLoss > 0)
        {
            var normalizer = Engine.TensorSubtract(Engine.TensorGatherClassValues(scores, flat), logProbability);   // log Σ exp(scores)
            loss = Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(Engine.TensorMultiply(normalizer, normalizer), NumOps.FromDouble(Settings.ZLoss)));
        }
        var count = Engine.TensorClampMin(Engine.ReduceSum(counted, new[] { 0 }, keepDims: false), NumOps.One);
        return Engine.TensorDivide(Engine.ReduceSum(Engine.TensorMultiply(loss, counted), new[] { 0 }, keepDims: false), count);
    }

    /// <summary>Texts as word piece ids <c>[texts, L]</c> to train on: each ends with the end token and is padded with 0.</summary>
    /// <param name="texts">The texts the model should write.</param>
    /// <remarks>Texts longer than <see cref="Pix2StructFamilyOptions.MaxSequenceLength"/> word pieces are cut.</remarks>
    public Tensor<T> EncodeTargets(IReadOnlyList<string> texts)
    {
        if (texts is null) throw new ArgumentNullException(nameof(texts));
        if (texts.Count == 0) throw new ArgumentException("Pass at least one text.", nameof(texts));
        var ids = texts.Select(text => Pieces(text).Take(MaxSequenceLength - 1).Append(EndToken).ToArray()).ToArray();
        int length = ids.Max(row => row.Length);
        return new Tensor<int>(ids.SelectMany(row => row.Concat(Enumerable.Repeat(StartToken, length - row.Length))).ToArray(),
            new[] { texts.Count, length }).Cast<T>();
    }

    #endregion

    #region Text

    private ITokenizer RequireTokenizer() => TextTokenizer ?? throw new InvalidOperationException(
        $"{GetType().Name} has no tokenizer, so it cannot read or write text. Pass one, or set PretrainedModelPath to a checkpoint folder that holds one.");

    private IEnumerable<int> Pieces(string text) => RequireTokenizer()
        .Encode(text ?? throw new ArgumentNullException(nameof(text)), new EncodingOptions { AddSpecialTokens = false }).TokenIds;

    /// <summary>Writes about one page: the word piece ids, without the end token.</summary>
    /// <param name="documentImage">A page <c>[C, H, W]</c> or <c>[1, C, H, W]</c>.</param>
    /// <param name="prompt">Word pieces the text starts with; they are not repeated in the result.</param>
    /// <param name="maxLength">Most word pieces to write; null uses <see cref="Pix2StructFamilyOptions.MaxSequenceLength"/>.</param>
    /// <param name="temperature">0 takes the likeliest word piece each time; higher values draw more freely.</param>
    public IReadOnlyList<int> GenerateTokens(Tensor<T> documentImage, IReadOnlyList<int>? prompt = null, int? maxLength = null, double temperature = 0.0) =>
        Generate(documentImage, prompt ?? Array.Empty<int>(), maxLength ?? MaxSequenceLength, temperature).Select(step => step.Token).ToList();

    private List<(int Token, T Probability)> Generate(Tensor<T> image, IReadOnlyList<int> prompt, int maxLength, double temperature)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        ValidateImageShape(image);
        if (image.Rank == 4 && image.Shape[0] != 1) throw new ArgumentException($"Pass one page at a time; got {image.Shape[0]}.", nameof(image));
        if (maxLength <= 0) throw new ArgumentOutOfRangeException(nameof(maxLength), maxLength, "Use a positive number.");
        if (!(temperature >= 0) || double.IsInfinity(temperature)) throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "Use 0 or more.");
        int vocabulary = Settings.VocabSize;
        foreach (int id in prompt)
            if (id < 0 || id >= vocabulary) throw new ArgumentException($"Word piece id {id} is outside the vocabulary of {vocabulary}.", nameof(prompt));

        SetTrainingMode(false);
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var pages = PreprocessDocument(image);
        var read = new List<int> { StartToken };
        read.AddRange(prompt);
        Func<Tensor<T>> next;   // Scores [1, L, vocabulary] of what follows the text so far.
        if (RunsLayers)
        {
            var network = Network;
            var state = network.StartDecoding(network.Encode(pages));
            next = () => network.Step(Row(read.Skip(state.Length).ToArray()), state);
        }
        else
        {
            var page = EncodeForGraph(pages);
            next = () => GraphScores(page, Row(read.ToArray()));
        }

        var written = new List<(int Token, T Probability)>();
        T scale = NumOps.FromDouble(temperature);
        while (written.Count < maxLength)
        {
            var scores = next();
            var last = Engine.Reshape(Engine.TensorSlice(scores, new[] { 0, scores.Shape[1] - 1, 0 }, new[] { 1, 1, vocabulary }), new[] { 1, vocabulary });
            var (tokens, probabilities) = temperature > 0
                ? DocumentTensorOps.SampleWithProbabilities(Engine, last, scale, RandomHelper.Shared.Next())
                : DocumentTensorOps.GreedyWithProbabilities(Engine, last);
            if (tokens[0] == EndToken) break;
            written.Add((tokens[0], probabilities.ToArray()[0]));
            read.Add(tokens[0]);
        }
        return written;

        static Tensor<T> Row(int[] ids) => new Tensor<int>(ids, new[] { 1, ids.Length }).Cast<T>();
    }

    // The text, and the mean probability of its word pieces.
    private protected (string Text, T Confidence) Write(Tensor<T> image, IReadOnlyList<int> prompt, int maxLength, double temperature)
    {
        var tokenizer = RequireTokenizer();
        var written = Generate(image, prompt, maxLength, temperature);
        return (tokenizer.Decode(written.Select(step => step.Token).ToList(), skipSpecialTokens: true).Trim(),
            DocumentTensorOps.Mean(Engine, written.Select(step => step.Probability).ToArray()));
    }

    /// <inheritdoc/>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question) =>
        AnswerQuestion(documentImage, question, MaxSequenceLength, 0.0);

    /// <inheritdoc/>
    /// <remarks>The question is drawn above the page, as the published question answering checkpoints expect. The confidence is the mean
    /// probability of the answer's word pieces.</remarks>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question, int maxAnswerLength, double temperature = 0.0)
    {
        var watch = System.Diagnostics.Stopwatch.StartNew();
        RequireTokenizer();
        var (answer, confidence) = Write(AddQuestionHeader(documentImage, question), Array.Empty<int>(), maxAnswerLength, temperature);
        return new DocumentQAResult<T>
        {
            Answer = answer.Length > 0 ? answer : DocumentQAResult<T>.NoAnswerSentinel,
            Confidence = answer.Length > 0 ? confidence : NumOps.Zero,
            Question = question,
            ProcessingTimeMs = watch.Elapsed.TotalMilliseconds,
        };
    }

    /// <inheritdoc/>
    public IEnumerable<DocumentQAResult<T>> AnswerQuestions(Tensor<T> documentImage, IEnumerable<string> questions)
    {
        if (questions is null) throw new ArgumentNullException(nameof(questions));
        foreach (string question in questions) yield return AnswerQuestion(documentImage, question);
    }

    /// <inheritdoc/>
    /// <remarks>Each prompt is asked as a question, word for word.</remarks>
    public Dictionary<string, DocumentQAResult<T>> ExtractFields(Tensor<T> documentImage, IEnumerable<string> fieldPrompts)
    {
        if (fieldPrompts is null) throw new ArgumentNullException(nameof(fieldPrompts));
        var fields = new Dictionary<string, DocumentQAResult<T>>();
        foreach (string prompt in fieldPrompts) fields[prompt] = AnswerQuestion(documentImage, prompt);
        return fields;
    }

    /// <summary>Writes the text of a screenshot, or what the model was trained to write about one.</summary>
    /// <param name="screenshotImage">The page <c>[C, H, W]</c> or <c>[1, C, H, W]</c>.</param>
    /// <param name="prompt">How the text starts; the model continues it.</param>
    public string ParseScreenshot(Tensor<T> screenshotImage, string? prompt = null) =>
        Write(screenshotImage, prompt is { Length: > 0 } ? Pieces(prompt).ToArray() : Array.Empty<int>(), MaxSequenceLength, 0.0).Text;

    #endregion

    #region Pages

    /// <summary>Draws a question above a page, as the published question answering checkpoints were trained: use it on training pages
    /// too.</summary>
    /// <param name="documentImage">A page <c>[C, H, W]</c> or <c>[1, C, H, W]</c>, with white at
    /// <see cref="Pix2StructFamilyOptions.WhiteLevel"/>.</param>
    /// <param name="question">The question.</param>
    /// <returns>The page <c>[1, C, H', W']</c>, as wide as the wider of the two.</returns>
    public Tensor<T> AddQuestionHeader(Tensor<T> documentImage, string question)
    {
        if (documentImage is null) throw new ArgumentNullException(nameof(documentImage));
        if (string.IsNullOrWhiteSpace(question)) throw new ArgumentException("The question is empty.", nameof(question));
        ValidateImageShape(documentImage);
        var page = InColor(EnsureBatchDimension(documentImage));
        if (page.Shape[0] != 1 || page.Shape[1] != 3)
            throw new ArgumentException($"A question can be drawn above one page with 1 or 3 channels; got [{string.Join(", ", documentImage.Shape.ToArray())}].", nameof(documentImage));
        var drawn = Settings.QuestionRenderer is { } render ? render(question) : DrawText(question);
        if (drawn is null || drawn.Rank != 3 || drawn.Shape[0] != 3)
            throw new InvalidOperationException("QuestionRenderer must return an image [3, height, width].");
        var header = Engine.TensorMultiplyScalar(drawn.Cast<T>(), NumOps.FromDouble(Settings.WhiteLevel));
        int width = Math.Max(drawn.Shape[2], page.Shape[3]);
        return Engine.TensorConcatenate(new[] { Widen(Engine.Reshape(header, new[] { 1, 3, drawn.Shape[1], drawn.Shape[2] })), Widen(page) }, 2);

        Tensor<T> Widen(Tensor<T> image)
        {
            var wide = ResizeBicubic(image, Math.Max(1, (int)(image.Shape[2] * ((double)width / image.Shape[3]))), width);
            return Engine.TensorClamp(wide, NumOps.Zero, NumOps.FromDouble(Settings.WhiteLevel));   // The filter overshoots at edges.
        }
    }

    // Black letters of 35 pixels on white, lines of at most 80 characters, 5 pixels of margin.
    private static Tensor<double> DrawText(string text)
    {
        const int scale = 5, margin = 5, characters = 80;
        var lines = new List<string>();
        string line = "";
        foreach (string word in text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
        {
            string rest = word;
            if (line.Length > 0 && line.Length + 1 + rest.Length > characters)
            {
                lines.Add(line);
                line = "";
            }
            for (; rest.Length > characters; rest = rest.Substring(characters)) lines.Add(rest.Substring(0, characters));
            line = line.Length > 0 ? $"{line} {rest}" : rest;
        }
        lines.Add(line);
        int pitch = (BitmapFont5x7.GlyphHeight + 1) * scale;
        var image = Tensor<double>.CreateDefault(
            new[] { 3, (lines.Count * pitch) + (2 * margin), lines.Max(l => BitmapFont5x7.MeasureWidth(l, scale)) + (2 * margin) }, 1.0);
        var operations = MathHelper.GetNumericOperations<double>();
        for (int i = 0; i < lines.Count; i++) BitmapFont5x7.DrawText(image, operations, lines[i], margin, margin + (i * pitch), 0.0, 0.0, 0.0, scale);
        return image;
    }

    private Tensor<T> InColor(Tensor<T> pages) => pages.Shape[1] == 1 && Settings.Channels == 3
        ? Engine.TensorConcatenate(new[] { pages, pages, pages }, 1) : pages;

    /// <inheritdoc/>
    /// <remarks>Each page is standardized by its own mean and deviation, <c>(x - mean) / max(deviation, 1 / sqrt(values))</c>, then scaled
    /// to the patch budget.</remarks>
    protected override Tensor<T> ApplyDefaultPreprocessing(Tensor<T> rawImage) => ResizeToPatchBudget(
        DocumentTensorOps.StandardizePerImage(Engine, InColor(EnsureBatchDimension(rawImage))), Settings.MaxPatches, Settings.PatchSize);

    /// <inheritdoc/>
    protected override Tensor<T> ApplyDefaultPostprocessing(Tensor<T> modelOutput) => modelOutput;

    /// <inheritdoc/>
    public void ValidateInputShape(Tensor<T> documentImage) => ValidateImageShape(documentImage);

    /// <summary>The encoder's output for each patch, <c>[pages, patches, hidden]</c>.</summary>
    /// <param name="documentImage">Pages <c>[C, H, W]</c> or <c>[N, C, H, W]</c>.</param>
    public Tensor<T> EncodeDocument(Tensor<T> documentImage)
    {
        ValidateImageShape(documentImage);
        SetTrainingMode(false);
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var pages = PreprocessDocument(documentImage);
        if (RunsLayers) return Network.Encode(pages);
        return EncodeForGraph(pages).Memory ?? throw new NotSupportedException(
            "A single ONNX graph gives only the text scores. Pass a folder with encoder_model.onnx and decoder_model.onnx to read the encoder's output.");
    }

    /// <summary>
    /// Rescales the page, up or down and keeping its aspect ratio, to the largest patch grid that fits in
    /// <c>MaxPatches</c> (Lee et al. 2023, section 2.1: "we scale the input image up or down so as to extract the
    /// maximal number of fixed-size patches that fit within the given sequence length").
    /// </summary>
    /// <remarks>
    /// The grid is the reference processor's: with s = sqrt(maxPatches * (p / H) * (p / W)), rows = floor(s * H / p) and
    /// columns = floor(s * W / p), each clamped to [1, maxPatches]. An image already on that grid is returned unchanged.
    /// </remarks>
    internal static Tensor<T> ResizeToPatchBudget(Tensor<T> image, int maxPatches, int patchSize)
    {
        if (maxPatches <= 0 || patchSize <= 0 || image.Rank != 4) return image;
        int height = image.Shape[2];
        int width = image.Shape[3];
        if (height <= 0 || width <= 0) return image;

        double scale = Math.Sqrt(maxPatches * ((double)patchSize / height) * ((double)patchSize / width));
        int rows = Math.Max(Math.Min((int)Math.Floor(scale * height / patchSize), maxPatches), 1);
        int columns = Math.Max(Math.Min((int)Math.Floor(scale * width / patchSize), maxPatches), 1);
        int targetHeight = rows * patchSize;
        int targetWidth = columns * patchSize;
        return targetHeight == height && targetWidth == width
            ? image
            : ResizeBilinearAntialiased(image, targetHeight, targetWidth);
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

    private sealed record GraphPage(Tensor<T> Patches, Tensor<T> Mask, Tensor<T>? Memory);

    // The published graphs read each patch as its row, its column and its pixels in the order row, column, channel, padded with
    // zeros to the patch budget; the mask is 1 for real patches.
    private GraphPage EncodeForGraph(Tensor<T> pages)
    {
        int size = Settings.PatchSize, batch = pages.Shape[0], channels = pages.Shape[1], rows = pages.Shape[2] / size, columns = pages.Shape[3] / size;
        int count = rows * columns, pixels = size * size * channels, budget = Math.Max(count, Settings.MaxPatches);
        if (pages.Shape[2] % size != 0 || pages.Shape[3] % size != 0)
            throw new ArgumentException($"The sides of a preprocessed page must be multiples of {size}; got {pages.Shape[2]} x {pages.Shape[3]}.", nameof(pages));
        var places = new Tensor<int>(Enumerable.Range(0, batch * count)
            .SelectMany(i => new[] { (i % count / columns) + 1, (i % count % columns) + 1 }).ToArray(), new[] { batch, count, 2 }).Cast<T>();
        var patches = Engine.Reshape(Engine.TensorPermute(Engine.Reshape(pages, new[] { batch, channels, rows, size, columns, size }),
            new[] { 0, 2, 4, 3, 5, 1 }), new[] { batch, count, pixels });
        patches = Engine.TensorConcatenate(new[] { places, patches }, 2);
        var mask = Tensor<T>.CreateDefault(new[] { batch, count }, NumOps.One);
        if (budget > count)
        {
            patches = Engine.TensorConcatenate(new[] { patches, new Tensor<T>(new[] { batch, budget - count, pixels + 2 }) }, 1);
            mask = Engine.TensorConcatenate(new[] { mask, new Tensor<T>(new[] { batch, budget - count }) }, 1);
        }
        return new GraphPage(patches, mask, OnnxEncoder is null ? null : Run(OnnxEncoder, "last_hidden_state", patches, mask, null, null));
    }

    private Tensor<T> GraphScores(GraphPage page, Tensor<T> tokens) => Run(
        OnnxDecoder ?? OnnxModel ?? throw new InvalidOperationException("No ONNX graph is loaded."), "logits", page.Patches, page.Mask, page.Memory, tokens);

    private static Tensor<T> Run(OnnxModel<T> graph, string output, Tensor<T> patches, Tensor<T> mask, Tensor<T>? memory, Tensor<T>? tokens)
    {
        var inputs = new Dictionary<string, Tensor<T>>();
        foreach (var input in graph.Metadata.Inputs)
        {
            inputs[input.Name] = input.Name switch
            {
                "flattened_patches" => patches,
                "attention_mask" or "encoder_attention_mask" => mask,
                "encoder_hidden_states" when memory is not null => memory,
                "decoder_input_ids" or "input_ids" when tokens is not null => tokens,
                "decoder_attention_mask" when tokens is not null => Tensor<T>.CreateDefault(tokens.Shape.ToArray(), MathHelper.GetNumericOperations<T>().One),
                _ => throw new NotSupportedException($"The ONNX graph asks for the input '{input.Name}', which a Pix2Struct export does not have."),
            };
        }
        var outputs = graph.Run(inputs);
        return outputs.TryGetValue(output, out var named) ? named : outputs.Values.First();
    }

    #endregion

    #region Description

    /// <inheritdoc/>
    public string GetModelSummary()
    {
        var o = Settings;
        return string.Join(Environment.NewLine,
            $"{GetType().Name.Split('`')[0]} ({(RunsLayers ? "native" : "ONNX")})",
            $"Encoder: {o.NumEncoderLayers} layers over up to {o.MaxPatches} patches of {o.PatchSize} x {o.PatchSize} pixels",
            $"Decoder: {o.NumDecoderLayers} layers, up to {MaxSequenceLength} of {o.VocabSize} word pieces",
            $"Hidden width {o.HiddenDim}, feed-forward width {o.FeedForwardDim}, {o.NumHeads} heads of {o.KeyValueDim}");
    }

    private protected ModelMetadata<T> Describe(string name, string description) => new()
    {
        Name = name,
        Description = description,
        FeatureCount = Settings.HiddenDim,
        Complexity = Settings.NumEncoderLayers + Settings.NumDecoderLayers,
        AdditionalInfo = new Dictionary<string, object>
        {
            { "hidden_dim", Settings.HiddenDim },
            { "feed_forward_dim", Settings.FeedForwardDim },
            { "num_encoder_layers", Settings.NumEncoderLayers },
            { "num_decoder_layers", Settings.NumDecoderLayers },
            { "num_heads", Settings.NumHeads },
            { "patch_size", Settings.PatchSize },
            { "max_patches", Settings.MaxPatches },
            { "vocab_size", Settings.VocabSize },
            { "use_native_mode", RunsLayers },
        },
        ModelDataProvider = () => RunsLayers && !_layersBuilt ? Array.Empty<byte>() : SafeSerialize(),
    };

    #endregion
}
