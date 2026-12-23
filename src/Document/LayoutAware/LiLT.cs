using AiDotNet.Attributes;
using AiDotNet.Document.Interfaces;
using AiDotNet.Document.Options;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Validation;

namespace AiDotNet.Document.LayoutAware;

/// <summary>
/// LiLT (Wang et al. 2022): a text Transformer and a narrow layout Transformer side by side, each adding the other's attention
/// scores to its own.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Because the layout stream is separate, it was trained once and can be paired with the text model of any language. The model
/// reads words and their boxes, not the page image.
/// </para>
/// <para>What <c>Predict</c> and <c>Train</c> take as input:</para>
/// <list type="bullet">
/// <item><c>[B, L, 5]</c> or <c>[L, 5]</c>: token rows (id, left, top, right, bottom), from <see cref="LayoutDocumentModelBase{T}.EncodeWords"/>;</item>
/// <item><c>[B, L]</c> or <c>[L]</c>: token ids without boxes.</item>
/// </list>
/// <para>
/// What they give or expect: class scores <c>[B, L, classes]</c> with one class id per token as target (-100 where a token is
/// not counted); start and end scores <c>[B, 2, L]</c> with the two positions as target; or page scores <c>[B, classes]</c>
/// with one class id as target. <see cref="LayoutDocumentOptions.Task"/> chooses.
/// </para>
/// <para>
/// <b>For Beginners:</b> An OCR engine first finds the words of a scanned page and where they are. This model then says what
/// each word is, or finds the words that answer a question:
/// <code>
/// var options = new LiLTOptions { PretrainedModelPath = "folder-with-a-checkpoint" };
/// var model = new LiLT&lt;float&gt;(architecture, options);
/// var labels = model.LabelWords(null, words, boxes);
/// </code>
/// </para>
/// <para>The network follows the paper and Hugging Face's Apache-2.0 implementation; the published weights are under the MIT
/// licence.</para>
/// <para>
/// <b>Reference:</b> "LiLT: A Simple yet Effective Language-Independent Layout Transformer for Structured Document
/// Understanding", https://arxiv.org/abs/2202.13669
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("LiLT: A Simple yet Effective Language-Independent Layout Transformer for Structured Document Understanding", "https://doi.org/10.48550/arXiv.2202.13669", Year = 2022, Authors = "Jiapeng Wang, Lianwen Jin, Kai Ding")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 2e-5, Beta1 = 0.9, Beta2 = 0.999,
                WeightDecay = 0.01, ReferenceBatchSize = 96,
                Source = "Wang et al. 2022, Sec. 4.1: LiLT BASE is pre-trained with Adam at a learning "
                        + "rate of 2e-5, a weight decay of 1e-2 and betas (0.9, 0.999), at a batch size "
                        + "of 96 for 5 epochs.")]
public partial class LiLT<T> : LayoutDocumentModelBase<T>, ILayoutDetector<T>, IDocumentQA<T>
{
    private readonly LiLTOptions _options;
    private readonly bool _useNativeMode;
    private readonly ITokenizer? _tokenizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <inheritdoc/>
    public int ExpectedImageSize => ImageSize;

    /// <inheritdoc/>
    private protected override LayoutDocumentOptions LayoutSettings => _options;

    /// <inheritdoc/>
    private protected override bool RunsLayers => _useNativeMode;

    /// <inheritdoc/>
    private protected override string CheckpointPrefix => "lilt.";

    /// <inheritdoc/>
    private protected override bool TwoLayerHead => _options.Task == LayoutDocumentTask.PageClassification;

    /// <inheritdoc/>
    private protected override ITokenizer? TextTokenizer => _tokenizer;

    /// <inheritdoc/>
    private protected override int QuestionSeparators => 2;

    /// <inheritdoc/>
    // The published English checkpoint's tokenizer gives the closing token an empty box, the multilingual one the far corner.
    private protected override double[] SeparatorBox => _options.TextBackbone == "roberta-base" ? new double[4] : base.SeparatorBox;

    /// <summary>The text model whose vocabulary the text stream reads.</summary>
    public string TextBackbone => _options.TextBackbone;

    /// <inheritdoc/>
    public IReadOnlyList<LayoutElementType> SupportedElementTypes { get; } =
    [
        LayoutElementType.Text,
        LayoutElementType.Title,
        LayoutElementType.List,
        LayoutElementType.Table,
        LayoutElementType.Figure,
    ];

    /// <summary>
    /// Creates a LiLT that runs an exported ONNX graph.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="onnxModelPath">Path to the ONNX file, with the inputs <c>input_ids</c>, <c>bbox</c> and <c>attention_mask</c> as
    /// Hugging Face exports them.</param>
    /// <param name="tokenizer">The tokenizer the graph was trained with.</param>
    /// <param name="options">Sizes and task of the exported model.</param>
    /// <param name="optimizer">Not used by an ONNX graph, which does not train.</param>
    /// <param name="lossFunction">The loss reported by the model (cross-entropy if null).</param>
    /// <exception cref="FileNotFoundException">The ONNX file doesn't exist.</exception>
    public LiLT(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ITokenizer tokenizer,
        LiLTOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), (options ?? new LiLTOptions()).MaxGradNorm)
    {
        _options = options ?? new LiLTOptions();
        Options = _options;
        if (string.IsNullOrWhiteSpace(onnxModelPath)) throw new ArgumentNullException(nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath)) throw new FileNotFoundException($"ONNX model file not found: {onnxModelPath}", onnxModelPath);
        Guard.NotNull(tokenizer);
        // Validated after the path checks, so a missing file is reported as one.
        _options.Validate();
        _tokenizer = tokenizer;
        _useNativeMode = false;
        MaxSequenceLength = _options.MaxSequenceLength;
        _optimizer = optimizer ?? CreateDefaultOptimizer();
        OnnxModel = new OnnxModel<T>(onnxModelPath);
    }

    /// <summary>
    /// Creates a LiLT that trains and predicts with this library's layers.
    /// </summary>
    /// <param name="architecture">The neural network architecture. Its <c>Layers</c>, when given, replace the whole network.</param>
    /// <param name="options">Sizes, task and pretrained folder; the defaults are lilt-roberta-en-base.</param>
    /// <param name="tokenizer">The tokenizer of the text. If null, the one in <see cref="LayoutDocumentOptions.PretrainedModelPath"/>;
    /// without either, the model takes token ids only.</param>
    /// <param name="optimizer">The optimizer (Adam at <see cref="LayoutDocumentOptions.LearningRate"/> if null).</param>
    /// <param name="lossFunction">The loss (cross-entropy if null).</param>
    public LiLT(
        NeuralNetworkArchitecture<T> architecture,
        LiLTOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), (options ?? new LiLTOptions()).MaxGradNorm)
    {
        _options = options ?? new LiLTOptions();
        _options.Validate();
        Options = _options;
        _useNativeMode = true;
        MaxSequenceLength = _options.MaxSequenceLength;
        string? pretrained = CheckpointFolder(_options);
        _tokenizer = tokenizer ?? (pretrained is null ? null : AutoTokenizer.FromPretrained(pretrained));
        _optimizer = optimizer ?? CreateDefaultOptimizer();
        InitializeLayers();
        if (pretrained is not null) LoadPretrained(pretrained);
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer() =>
        PaperOptimizerFactory.VerifyHandBuilt(this, new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                EnableGradientClipping = _options.MaxGradNorm > 0,
                MaxGradientNorm = _options.MaxGradNorm > 0 ? _options.MaxGradNorm : 1.0,
            }));

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is { Count: > 0 })
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
            return;
        }
        Layers.AddRange(CreateDefaultLayers());
    }

    private IEnumerable<ILayer<T>> CreateDefaultLayers()
    {
        var o = _options;
        yield return new LiltEncoderLayer<T>(o.VocabSize, o.MaxPositionEmbeddings, o.MaxBoxPositionEmbeddings, o.CoordinateSize,
            o.ShapeSize, o.HiddenDim, o.IntermediateDim, o.NumLayers, o.NumHeads, o.PaddingTokenId, o.ChannelShrinkRatio,
            o.LayerNormEpsilon, o.DropoutRate, o.AttentionDropoutRate);
        foreach (var layer in CreateHead(dropoutFirst: o.Task != LayoutDocumentTask.QuestionAnswering)) yield return layer;
    }

    /// <inheritdoc/>
    public void ValidateInputShape(Tensor<T> documentImage) => ValidateImageShape(documentImage);

    /// <inheritdoc/>
    protected override Tensor<T> ApplyDefaultPreprocessing(Tensor<T> rawImage) => throw new NotSupportedException(
        "LiLT reads words and their boxes, not page images: pass token rows from EncodeWords.");

    /// <inheritdoc/>
    private protected override Tensor<T> RunGraph(Tensor<T> prepared) => GraphScores(GraphInputs(
        prepared.Rank == 3 ? prepared : Engine.Reshape(prepared, new[] { 1, prepared.Shape[0], prepared.Shape[1] })));

    #region Pages

    /// <inheritdoc/>
    private protected override Tensor<T> ScoreRows(Tensor<T> rows, Tensor<T>? documentImage) => Predict(rows);

    /// <summary>The model's scores for token ids and their boxes.</summary>
    /// <param name="textTokens">Token ids <c>[L]</c> or <c>[B, L]</c>.</param>
    /// <param name="layoutBoxes">Boxes <c>[L, 4]</c> or <c>[B, L, 4]</c> on the 0 to 1000 grid; null gives every token an empty
    /// box.</param>
    public Tensor<T> EncodeDualStream(Tensor<T> textTokens, Tensor<T>? layoutBoxes)
    {
        if (textTokens is null) throw new ArgumentNullException(nameof(textTokens));
        int[] shape = textTokens.Shape.ToArray(), boxShape = shape.Append(4).ToArray();
        layoutBoxes ??= new Tensor<T>(boxShape);
        if (!layoutBoxes.Shape.ToArray().SequenceEqual(boxShape))
            throw new ArgumentException($"Expected boxes [{string.Join(", ", boxShape)}]; got [{string.Join(", ", layoutBoxes.Shape.ToArray())}].", nameof(layoutBoxes));
        var rows = Engine.TensorConcatenate(new[] { Engine.Reshape(textTokens, shape.Append(1).ToArray()), layoutBoxes }, shape.Length);
        CheckRows(rows);
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Forward(rows);
    }

    /// <summary>The text stream's hidden states <c>[B, L, hidden]</c> for any input <c>Predict</c> takes.</summary>
    public Tensor<T> EncodeDocument(Tensor<T> documentImage) => HiddenStates(documentImage);

    /// <inheritdoc/>
    public DocumentLayoutResult<T> DetectLayout(Tensor<T> documentImage) => DetectLayout(documentImage, 0.5);

    /// <inheritdoc/>
    /// <remarks>LiLT labels words; it was not built to find regions.</remarks>
    public DocumentLayoutResult<T> DetectLayout(Tensor<T> documentImage, double confidenceThreshold) => throw RegionsNotLocated("LiLT");

    /// <inheritdoc/>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question) => throw WordsNeeded("LiLT");

    /// <inheritdoc/>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question, int maxAnswerLength, double temperature = 0.0) =>
        throw WordsNeeded("LiLT");

    /// <inheritdoc/>
    public IEnumerable<DocumentQAResult<T>> AnswerQuestions(Tensor<T> documentImage, IEnumerable<string> questions) => throw WordsNeeded("LiLT");

    /// <inheritdoc/>
    public Dictionary<string, DocumentQAResult<T>> ExtractFields(Tensor<T> documentImage, IEnumerable<string> fieldPrompts) =>
        throw WordsNeeded("LiLT");

    #endregion

    /// <inheritdoc/>
    public string GetModelSummary()
    {
        var o = _options;
        return string.Join(Environment.NewLine,
            "=== LiLT ===",
            $"Mode: {(_useNativeMode ? "native" : "ONNX")}",
            $"Task: {o.Task}",
            $"Encoder: {o.NumLayers} layers, {o.NumHeads} heads, width {o.HiddenDim}, feed-forward {o.IntermediateDim}",
            $"Text: {o.VocabSize} ids, up to {o.MaxSequenceLength} tokens",
            $"Layout stream: width {o.HiddenDim / o.ChannelShrinkRatio}",
            $"Parameters: {(_useNativeMode ? ParameterCount.ToString(System.Globalization.CultureInfo.InvariantCulture) : "in the ONNX graph")}");
    }

    /// <inheritdoc/>
    protected override Tensor<T> ApplyDefaultPostprocessing(Tensor<T> modelOutput) => Engine.Softmax(modelOutput, -1);

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        Name = "LiLT",
        Description = "LiLT for language-independent layout understanding (ACL 2022)",
        FeatureCount = _options.HiddenDim,
        Complexity = _options.NumLayers,
        AdditionalInfo = new Dictionary<string, object>
        {
            { "task", _options.Task.ToString() },
            { "hidden_dim", _options.HiddenDim },
            { "num_layers", _options.NumLayers },
            { "num_heads", _options.NumHeads },
            { "vocab_size", _options.VocabSize },
            { "max_seq_length", MaxSequenceLength },
            { "text_backbone", _options.TextBackbone },
            { "num_classes", _options.NumClasses },
            { "use_native_mode", _useNativeMode },
        },
        ModelDataProvider = () => SafeSerialize(),
    };
}
