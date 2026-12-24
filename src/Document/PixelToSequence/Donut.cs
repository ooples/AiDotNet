using AiDotNet.Attributes;
using AiDotNet.Document.Interfaces;
using AiDotNet.Document.Options;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.Document.PixelToSequence;

/// <summary>
/// Donut (Kim et al. 2022): reads a page straight from its pixels and writes its fields, an answer or its text, without a separate
/// text recognizer.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A Swin Transformer encodes the page and the first four layers of a multilingual BART write a text that stands for JSON. A prompt
/// names the task. NAVER publishes a base model and models for receipts, train tickets, document types and questions (MIT licence).
/// </para>
/// <para><b>For Beginners:</b> Download a checkpoint such as <c>naver-clova-ix/donut-base-finetuned-cord-v2</c> and convert it to
/// safetensors, then let it read a receipt:
/// <code>
/// var options = new DonutOptions { PretrainedModelPath = "checkpoints/donut-cord", ImageHeight = 1280, ImageWidth = 960 };
/// var model = new Donut&lt;float&gt;(architecture, options);
/// string json = model.ParseDocument(receipt, "cord-v2");
/// </code>
/// To teach it your own fields, turn the JSON of each page into text and list the new tokens:
/// <code>
/// options.AdditionalTokens = Donut&lt;float&gt;.FieldTokens(documents).Prepend("&lt;s_invoice&gt;").ToArray();
/// var model = new Donut&lt;float&gt;(architecture, options);
/// var texts = model.EncodeTargets(documents.Select(d =&gt; model.JsonToText(d)).ToList(), documents.Select(_ =&gt; "&lt;s_invoice&gt;").ToList());
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "OCR-free Document Understanding Transformer" (ECCV 2022), https://arxiv.org/abs/2111.15664
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.TextGeneration)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("OCR-free Document Understanding Transformer", "https://doi.org/10.48550/arXiv.2111.15664", Year = 2022, Authors = "Geewook Kim, Teakgyu Hong, Moonbin Yim, JeongYeon Nam, Jinyoung Park, Jinyeong Yim, Wonseok Hwang, Sangdoo Yun, Dongyoon Han, Seunghyun Park")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 3e-5,
                Source = "Kim et al. 2022, appendix A.5: Adam with a decreasing rate; fine-tuning selects one from 1e-5 to 1e-4 and a gradient norm from 0.05 to 1.0. The rate, warm-up and cosine are those of the authors' train_cord.yaml.")]
public partial class Donut<T> : DonutModelBase<T>, IOCRModel<T>
{
    private readonly DonutOptions _options;
    private readonly bool _useNativeMode;
    private readonly string? _onnxModelPath;
    private readonly ITokenizer? _tokenizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    private protected override DonutFamilyOptions Settings => _options;

    private protected override bool RunsLayers => _useNativeMode;

    private protected override ITokenizer? TextTokenizer => _tokenizer;

    /// <summary>Runs an exported Donut model.</summary>
    /// <param name="architecture">The architecture; its layers are not used.</param>
    /// <param name="onnxModelPath">An ONNX graph that takes <c>pixel_values</c> and <c>decoder_input_ids</c>, or a folder with Optimum's
    /// <c>encoder_model.onnx</c> and <c>decoder_model.onnx</c>.</param>
    /// <param name="tokenizer">Tokenizer of the exported model; without one the text methods do not work.</param>
    /// <param name="options">Sizes and prompts of the exported model.</param>
    /// <exception cref="FileNotFoundException">There is no graph at the path.</exception>
    public Donut(NeuralNetworkArchitecture<T> architecture, string onnxModelPath, ITokenizer? tokenizer = null, DonutOptions? options = null)
        : base(architecture, null, 0)
    {
        _options = options ?? new DonutOptions();
        Options = _options;
        _useNativeMode = false;
        _onnxModelPath = onnxModelPath;
        StartOnnx(onnxModelPath);
        _options.Validate();
        _tokenizer = PrepareTokenizer(tokenizer);
    }

    /// <summary>Creates a Donut model that can be trained.</summary>
    /// <param name="architecture">The architecture. Layers given in it replace the network of the paper.</param>
    /// <param name="options">Sizes, checkpoint folder, prompts and training settings; null uses the published base model's.</param>
    /// <param name="tokenizer">Tokenizer for prompts and texts; null uses the one in
    /// <see cref="DonutFamilyOptions.PretrainedModelPath"/>. Without one the text methods do not work.</param>
    /// <param name="optimizer">Optimizer; null uses the authors' Adam.</param>
    /// <param name="lossFunction">Loss over the scores <c>[word pieces, vocabulary]</c> and the ids, where -100 does not count; null
    /// uses the cross-entropy.</param>
    public Donut(
        NeuralNetworkArchitecture<T> architecture,
        DonutOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction, (options ?? new DonutOptions()).MaxGradNorm)
    {
        _options = options ?? new DonutOptions();
        _options.Validate();
        Options = _options;
        _useNativeMode = true;
        _tokenizer = PrepareTokenizer(tokenizer);
        _optimizer = optimizer ?? CreateDefaultOptimizer();
        StartNative();
    }

    private AdamOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer() => new(this, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
    {
        InitialLearningRate = _options.LearningRate,
        LearningRateScheduler = new LinearWarmupScheduler(_options.LearningRate, _options.WarmupSteps, _options.TrainingSteps, 0.0,
            LinearWarmupScheduler.DecayMode.Cosine, 0.0),
        SchedulerStepMode = SchedulerStepMode.StepPerBatch,
        EnableGradientClipping = _options.MaxGradNorm > 0,
        MaxGradientNorm = _options.MaxGradNorm > 0 ? _options.MaxGradNorm : 1.0,
    });

    /// <summary>Languages of the synthetic pages the published base model learned to read.</summary>
    public IReadOnlyList<string> SupportedLanguages { get; } = new[] { "en", "ko", "ja", "zh" };

    /// <inheritdoc/>
    public bool IsOCRFree => true;

    /// <inheritdoc/>
    /// <remarks>Puts the question into <see cref="DonutOptions.QuestionPrompt"/>. The confidence is the mean probability of the
    /// written word pieces.</remarks>
    public override DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question, int maxAnswerLength, double temperature = 0.0)
    {
        if (string.IsNullOrWhiteSpace(question)) throw new ArgumentException("The question is empty.", nameof(question));
        string prompt = _options.QuestionPrompt.Replace("{0}", question.Trim());
        return Answer(question, () =>
        {
            var (text, confidence) = Write(documentImage, Pieces(prompt).ToArray(), maxAnswerLength, temperature);
            int end = text.IndexOf("</s_answer>", StringComparison.OrdinalIgnoreCase);
            return (WithoutMarkup(end < 0 ? text : text.Substring(0, end)), confidence);
        });
    }

    /// <summary>Reads the fields of a page as JSON.</summary>
    /// <param name="documentImage">The page <c>[C, H, W]</c> or <c>[1, C, H, W]</c>.</param>
    /// <param name="documentType">The task the checkpoint was trained on, such as <c>cord-v2</c> for receipts; the prompt is
    /// <c>&lt;s_name&gt;</c>.</param>
    /// <returns>The fields as a JSON object, or an object with <c>text_sequence</c> if the model wrote text without fields.</returns>
    public string ParseDocument(Tensor<T> documentImage, string documentType)
    {
        if (string.IsNullOrWhiteSpace(documentType)) throw new ArgumentException("Name the task the model was trained on.", nameof(documentType));
        return TextToJson(Write(documentImage, Pieces($"<s_{documentType}>").ToArray(), MaxSequenceLength, 0.0).Text);
    }

    /// <inheritdoc/>
    /// <remarks>The model writes the text of the whole page and does not say where words are, so there are no words, lines or blocks in
    /// the result. The published base model reads this way; a model trained on another task has mostly forgotten it.</remarks>
    public OCRResult<T> RecognizeText(Tensor<T> documentImage)
    {
        var watch = System.Diagnostics.Stopwatch.StartNew();
        var (text, confidence) = Write(documentImage, Pieces(_options.ReadingPrompt).ToArray(), MaxSequenceLength, 0.0);
        return new OCRResult<T>
        {
            FullText = WithoutMarkup(text),
            AverageConfidence = confidence,
            ProcessingTimeMs = watch.Elapsed.TotalMilliseconds,
        };
    }

    /// <inheritdoc/>
    public OCRResult<T> RecognizeTextInRegion(Tensor<T> documentImage, Vector<T> region)
    {
        ValidateImageShape(documentImage);
        if (region is null) throw new ArgumentNullException(nameof(region));
        double[] box = new Tensor<T>(new[] { region.Length }, region).Cast<double>().ToArray();
        if (box.Length != 4 || box.Any(v => !(v >= 0 && v <= 1)) || box[2] <= box[0] || box[3] <= box[1])
            throw new ArgumentException("A region is [left, top, right, bottom] as fractions of the page, with left < right and top < bottom.", nameof(region));
        var page = EnsureBatchDimension(documentImage);
        int height = page.Shape[2], width = page.Shape[3];
        int left = (int)Math.Floor(box[0] * width), top = (int)Math.Floor(box[1] * height);
        int right = Math.Min(width, (int)Math.Ceiling(box[2] * width)), bottom = Math.Min(height, (int)Math.Ceiling(box[3] * height));
        return RecognizeText(Engine.TensorSlice(page, new[] { 0, 0, top, left }, new[] { page.Shape[0], page.Shape[1], bottom - top, right - left }));
    }

    // The markup stays, so that fields can be told apart.
    private protected override string TextOf(IReadOnlyList<int> ids) => WithMarkup(ids).Trim();

    private static string WithoutMarkup(string text) => RegexHelper.Replace(text, @"</?s_[^<>]+>|<sep/>", " ").Trim();

    /// <summary>Writes a JSON value as the text Donut is trained on: <c>&lt;s_key&gt;value&lt;/s_key&gt;</c> for each field and
    /// <c>&lt;sep/&gt;</c> between the items of a list.</summary>
    /// <param name="json">The JSON, for example what a receipt says.</param>
    /// <param name="sortKeys">Whether fields come in reverse alphabetical order, as the authors' code writes them by default; false
    /// keeps the order they have.</param>
    /// <remarks>Pass the result to <see cref="DonutModelBase{T}.EncodeTargets"/>. <see cref="FieldTokens"/> lists the tokens your fields need.</remarks>
    public string JsonToText(string json, bool sortKeys = true) => DonutMarkup.Write(DonutMarkup.Parse(json), sortKeys,
        name => _tokenizer is not null && _tokenizer.Vocabulary.ContainsToken($"<{name}/>"));

    /// <summary>Reads the text Donut writes back into JSON.</summary>
    /// <param name="text">Text with <c>&lt;s_key&gt;</c> markup.</param>
    /// <returns>A JSON object, a list if the text holds several records, or <c>{"text_sequence": text}</c> if it has no fields.</returns>
    public string TextToJson(string text) => DonutMarkup.Read(text ?? throw new ArgumentNullException(nameof(text)), inner: false,
        token => _tokenizer is not null && _tokenizer.Vocabulary.ContainsToken(token)).ToString(Newtonsoft.Json.Formatting.None);

    /// <summary>The special tokens that the fields of your training data need.</summary>
    /// <param name="documents">The training data, one JSON value per page.</param>
    /// <returns>A start and an end token for every field name, in alphabetical order. Put those the tokenizer does not know, and the token
    /// of your task's prompt, into <see cref="DonutFamilyOptions.AdditionalTokens"/>.</returns>
    public static IReadOnlyList<string> FieldTokens(IEnumerable<string> documents)
    {
        if (documents is null) throw new ArgumentNullException(nameof(documents));
        return documents.SelectMany(document => DonutMarkup.Keys(DonutMarkup.Parse(document))).Distinct()
            .SelectMany(key => new[] { $"<s_{key}>", $"</s_{key}>" }).OrderBy(token => token, StringComparer.Ordinal).ToArray();
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => Describe("Donut", "Donut, reading documents without OCR (ECCV 2022)");
}
