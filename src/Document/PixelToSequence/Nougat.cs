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
using AiDotNet.Postprocessing.Document;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.Document.PixelToSequence;

/// <summary>
/// Nougat (Blecher et al. 2023): reads a page of a scientific paper from its pixels and writes it as Markdown, with formulas and tables
/// in LaTeX.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The network is Donut's (Kim et al. 2022) with a smaller page and a longer text. The published weights allow non-commercial use only
/// (CC BY-NC 4.0).
/// </para>
/// <para><b>For Beginners:</b> Render a PDF page at 96 DPI, download the checkpoint <c>facebook/nougat-base</c>, then:
/// <code>
/// var options = new NougatOptions { PretrainedModelPath = "checkpoints/nougat-base" };
/// var model = new Nougat&lt;float&gt;(architecture, options);
/// string markdown = model.ParseAcademicDocument(page);
/// </code>
/// For <c>facebook/nougat-small</c> also set <c>NumDecoderLayers = 4</c> and <c>MaxSequenceLength = 3584</c>.
/// </para>
/// <para>
/// <b>Reference:</b> "Nougat: Neural Optical Understanding for Academic Documents" (2023), https://arxiv.org/abs/2308.13418
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.TextGeneration)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Nougat: Neural Optical Understanding for Academic Documents", "https://doi.org/10.48550/arXiv.2308.13418", Year = 2023, Authors = "Lukas Blecher, Guillem Cucurull, Thomas Scialom, Robert Stojnic")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 5e-5, ReferenceBatchSize = 192,
                MinLearningRate = 7.5e-6, DecayRate = 0.9996, StepSize = 15,
                Schedule = LearningRateSchedulerType.Exponential,
                Source = "Blecher et al. 2023, Sec. 3.1: AdamW for 3 epochs at an effective batch size of 192, with a learning rate of "
                        + "5e-5 reduced by a factor of 0.9996 every 15 updates until it reaches 7.5e-6.")]
public partial class Nougat<T> : DonutModelBase<T>
{
    // The authors' settings: scores in windows of 15, their variances in windows of 200.
    private const int ScoreWindow = 15;
    private const int VarianceWindow = 200;

    private readonly NougatOptions _options;
    private readonly bool _useNativeMode;
    private readonly string? _onnxModelPath;
    private readonly ITokenizer? _tokenizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    private protected override DonutFamilyOptions Settings => _options;

    private protected override bool RunsLayers => _useNativeMode;

    private protected override ITokenizer? TextTokenizer => _tokenizer;

    private protected override bool CutsMargins => _options.CropMargins;

    /// <summary>Runs an exported Nougat model.</summary>
    /// <param name="architecture">The architecture; its layers are not used.</param>
    /// <param name="onnxModelPath">An ONNX graph that takes <c>pixel_values</c> and <c>decoder_input_ids</c>, or a folder with Optimum's
    /// <c>encoder_model.onnx</c> and <c>decoder_model.onnx</c>.</param>
    /// <param name="tokenizer">Tokenizer of the exported model; without one the text methods do not work.</param>
    /// <param name="options">Sizes of the exported model and how to clean its text.</param>
    /// <exception cref="FileNotFoundException">There is no graph at the path.</exception>
    public Nougat(NeuralNetworkArchitecture<T> architecture, string onnxModelPath, ITokenizer? tokenizer = null, NougatOptions? options = null)
        : base(architecture, null, 0)
    {
        _options = options ?? new NougatOptions();
        Options = _options;
        _useNativeMode = false;
        _onnxModelPath = onnxModelPath;
        StartOnnx(onnxModelPath);
        _options.Validate();
        _tokenizer = PrepareTokenizer(tokenizer);
    }

    /// <summary>Creates a Nougat model that can be trained.</summary>
    /// <param name="architecture">The architecture. Layers given in it replace the network of the paper.</param>
    /// <param name="options">Sizes, checkpoint folder and training settings; null uses the published base model's.</param>
    /// <param name="tokenizer">Tokenizer for texts; null uses the one in <see cref="DonutFamilyOptions.PretrainedModelPath"/>. Without
    /// one the text methods do not work.</param>
    /// <param name="optimizer">Optimizer; null uses the paper's AdamW.</param>
    /// <param name="lossFunction">Loss over the scores <c>[word pieces, vocabulary]</c> and the ids, where -100 does not count; null
    /// uses the cross-entropy.</param>
    public Nougat(
        NeuralNetworkArchitecture<T> architecture,
        NougatOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction, (options ?? new NougatOptions()).MaxGradNorm)
    {
        _options = options ?? new NougatOptions();
        _options.Validate();
        Options = _options;
        _useNativeMode = true;
        _tokenizer = PrepareTokenizer(tokenizer);
        _optimizer = optimizer ?? CreateDefaultOptimizer();
        StartNative();
    }

    private AdamWOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer() => new(this, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
    {
        InitialLearningRate = _options.LearningRate,
        WeightDecay = _options.WeightDecay,
        LearningRateScheduler = new StepLRScheduler(_options.LearningRate, _options.LearningRateDecaySteps, _options.LearningRateDecay, _options.FinalLearningRate),
        SchedulerStepMode = SchedulerStepMode.StepPerBatch,
        EnableGradientClipping = _options.MaxGradNorm > 0,
        MaxGradientNorm = _options.MaxGradNorm > 0 ? _options.MaxGradNorm : 1.0,
    });

    /// <summary>Whether formulas come as LaTeX.</summary>
    public bool SupportsLatex => true;

    /// <summary>Reads one page of a scientific document.</summary>
    /// <param name="pageImage">The page <c>[C, H, W]</c> or <c>[1, C, H, W]</c>.</param>
    /// <returns>Markdown, with formulas between <c>\( \)</c> or <c>\[ \]</c>; empty if the model only repeated itself, as it does on pages
    /// unlike those it learned from.</returns>
    public string ParseAcademicDocument(Tensor<T> pageImage) => ReadPage(pageImage).Text.Trim();

    /// <summary>Reads the pages of a scientific document and joins their texts.</summary>
    /// <param name="pageImages">The pages in order.</param>
    /// <returns>Markdown, where <c>[MISSING_PAGE_EMPTY:n]</c> stands for a page <c>n</c> (from 1) the model could not read.</returns>
    public string ParseAcademicDocument(IEnumerable<Tensor<T>> pageImages)
    {
        if (pageImages is null) throw new ArgumentNullException(nameof(pageImages));
        var texts = pageImages.Select((page, i) => ReadPage(page).Text is var text && text.Trim() is not ("" or "[MISSING_PAGE_POST]")
            ? text : $"\n\n[MISSING_PAGE_EMPTY:{i + 1}]\n\n");
        return RegexHelper.Replace(string.Concat(texts), @"\n{3,}", "\n\n").Trim();
    }

    /// <summary>Reads one page and returns its formulas.</summary>
    /// <param name="pageImage">The page <c>[C, H, W]</c> or <c>[1, C, H, W]</c>.</param>
    /// <returns>Each formula with its delimiters, in reading order.</returns>
    public IEnumerable<string> ExtractEquations(Tensor<T> pageImage) => Equations(ParseAcademicDocument(pageImage));

    internal static IEnumerable<string> Equations(string markdown) => RegexHelper
        .Matches(markdown, @"\\\[.+?\\\]|\\\(.+?\\\)|(?<!\\)(\$\$|\$)(.+?)(?<!\\)\1", System.Text.RegularExpressions.RegexOptions.Singleline)
        .Cast<System.Text.RegularExpressions.Match>().Select(match => match.Value).ToList();

    /// <inheritdoc/>
    /// <remarks>Nougat turns pages into Markdown and cannot answer other questions; ask for Markdown, or use Donut.</remarks>
    /// <exception cref="NotSupportedException">The question does not ask for Markdown.</exception>
    public override DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question, int maxAnswerLength, double temperature = 0.0)
    {
        if (question is null) throw new ArgumentNullException(nameof(question));
        if (question.IndexOf("markdown", StringComparison.OrdinalIgnoreCase) < 0) throw new NotSupportedException(
            "Nougat writes a page as Markdown and does not answer questions. Ask \"Convert to Markdown\", or use a model for document questions such as Donut.");
        return Answer(question, () =>
        {
            var (text, confidence) = Write(documentImage, Array.Empty<int>(), maxAnswerLength, temperature);
            return (text.Trim(), confidence);
        });
    }

    /// <summary>Reads the page once and looks for lines such as <c>Date: 12 May</c>.</summary>
    /// <param name="documentImage">The page.</param>
    /// <param name="fieldPrompts">Names of the fields.</param>
    /// <returns>For each name its value, or an empty answer with confidence 0 if the page has no such line.</returns>
    public override Dictionary<string, DocumentQAResult<T>> ExtractFields(Tensor<T> documentImage, IEnumerable<string> fieldPrompts)
    {
        if (fieldPrompts is null) throw new ArgumentNullException(nameof(fieldPrompts));
        var page = AnswerQuestion(documentImage, "Convert to Markdown");
        using var parser = new StructuredOutputParser<T>();
        var values = parser.ParseKeyValuePairs(page.Answer ?? "");
        return fieldPrompts.Distinct().ToDictionary(field => field, field =>
        {
            string value = values.TryGetValue(field, out var written) && !string.IsNullOrWhiteSpace(written) ? written : string.Empty;
            return new DocumentQAResult<T>
            {
                Question = field,
                Answer = value,
                Confidence = value.Length > 0 ? page.Confidence : NumOps.Zero,
                ProcessingTimeMs = page.ProcessingTimeMs,
            };
        });
    }

    private (string Text, T Confidence) ReadPage(Tensor<T> page) => Write(page, Array.Empty<int>(), MaxSequenceLength, 0.0);

    private protected override string TextOf(IReadOnlyList<int> ids)
    {
        if (ids.Count == 0) return "";
        string text = NougatText.Clean(RequireTokenizer().Decode(ids.ToList(), skipSpecialTokens: true));
        return _options.FixMarkdown ? NougatText.ForMarkdown(text) : text;
    }

    #region Repetition

    private protected override Func<double, bool>? StopRule() => _options.StopOnRepetition ? RepetitionStop() : null;

    // Stops at the second score in a row after which the last 200 window variances hardly vary.
    internal static Func<double, bool> RepetitionStop()
    {
        const double threshold = 0.015;
        var scores = new Queue<double>();
        var variances = new Queue<double>();
        bool warned = false;
        return score =>
        {
            Push(scores, score, ScoreWindow);
            // The first score has no variance, so the window is only complete one score later.
            Push(variances, scores.Count < 2 ? double.NaN : Variance(scores, scores.Count - 1) / scores.Count, VarianceWindow);
            bool still = variances.Count == VarianceWindow && Variance(variances, VarianceWindow - 1) < threshold;
            bool stop = still && warned;
            warned = still;
            return stop;
        };

        static void Push(Queue<double> window, double value, int size)
        {
            window.Enqueue(value);
            if (window.Count > size) window.Dequeue();
        }
    }

    private protected override IReadOnlyList<WrittenToken> Keep(IReadOnlyList<WrittenToken> written, bool ended)
    {
        if (!_options.StopOnRepetition || ended) return written;
        int length = LengthBeforeRepetition(written.Select(token => token.Score).ToArray());
        return length >= written.Count ? written : written.Take(length).ToList();
    }

    // How many word pieces come before a text that did not end starts to repeat itself.
    internal static int LengthBeforeRepetition(IReadOnlyList<double> scores)
    {
        const double threshold = 0.045;
        const int shortest = 10, margin = 120, surelyRepeating = 30;
        int count = scores.Count, windows = count - ScoreWindow;
        if (windows < shortest) return count;
        double[] variances = Enumerable.Range(0, windows).Select(i => Variance(scores.Skip(i).Take(ScoreWindow).ToArray(), ScoreWindow) / ScoreWindow).ToArray();
        // From which window on the variances to the end hardly vary: they must stay that way.
        int[] small = Enumerable.Range(0, windows - shortest).Where(i => Variance(variances.Skip(i + 1).ToArray(), windows - i - 1) < threshold).ToArray();
        if (small.Length < 2 || small[small.Length - 1] - small[0] != small.Length - 1) return count;
        int kept = (int)Math.Min((Math.Max(small[0], 1) * 1.08) + margin, 4095);
        if (kept / (double)count > 0.9) return count;
        // The authors count the start token, which is not among the scores.
        return small[0] < surelyRepeating ? 0 : kept - 1;
    }

    private static double Variance(IReadOnlyCollection<double> values, int divisor)
    {
        double mean = values.Average();
        return values.Sum(value => (value - mean) * (value - mean)) / divisor;
    }

    #endregion

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => Describe("Nougat", "Nougat, academic pages to Markdown (2023)");
}
