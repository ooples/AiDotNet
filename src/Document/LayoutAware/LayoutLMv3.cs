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
/// LayoutLMv3 (Huang et al. 2022): one Transformer that reads a page's words, their boxes and the page image together.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <see cref="LayoutDocumentOptions.Task"/> chooses the head, as in the paper's experiments: a class for every token (FUNSD, CORD),
/// the start and end of an answer (DocVQA), or a class for the page (RVL-CDIP).
/// </para>
/// <para>What <c>Predict</c> and <c>Train</c> take as input:</para>
/// <list type="bullet">
/// <item><c>[B, L, 5]</c> or <c>[L, 5]</c>: token rows (id, left, top, right, bottom), from <see cref="LayoutDocumentModelBase{T}.EncodeWords"/>;</item>
/// <item><c>[B, L]</c> or <c>[L]</c>: token ids without boxes;</item>
/// <item><c>[B, C, H, W]</c> or <c>[C, H, W]</c>: page images without text;</item>
/// <item><c>[B, 5L + CSS]</c>: text and image in one tensor, from <see cref="PackPage"/>.</item>
/// </list>
/// <para>
/// What they give or expect: class scores <c>[B, L, classes]</c> with one class id per token as target (-100 where a token is
/// not counted); start and end scores <c>[B, 2, S]</c> with the two positions as target; or page scores <c>[B, classes]</c>
/// with one class id as target.
/// </para>
/// <para>
/// <b>For Beginners:</b> An OCR engine first finds the words of a scanned page and where they are. This model then says what
/// each word is (a name, a total, a heading), or finds the words that answer a question:
/// <code>
/// var options = new LayoutLMv3Options { PretrainedModelPath = "folder-with-a-checkpoint" };
/// var model = new LayoutLMv3&lt;float&gt;(architecture, options);
/// var labels = model.LabelWords(pageImage, words, boxes);
/// </code>
/// </para>
/// <para>
/// The network follows the paper and Hugging Face's Apache-2.0 implementation. Microsoft's published weights are under
/// CC BY-NC-SA 4.0: they may not be used commercially. This library neither contains nor downloads them.
/// </para>
/// <para>
/// <b>Reference:</b> "LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking",
/// https://arxiv.org/abs/2204.08387
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking", "https://doi.org/10.48550/arXiv.2204.08387", Year = 2022, Authors = "Yupan Huang, Tengchao Lv, Lei Cui, Yutong Lu, Furu Wei")]
[PaperOptimizer(OptimizerKind.Adam, ReferenceBatchSize = 2048,
                Source = "Huang et al. 2022, Sec. 3: LayoutLMv3 is pre-trained with the Adam optimizer "
                        + "at a batch size of 2,048 for 500,000 steps. No learning rate or warmup is "
                        + "declared because both vary by model size -- 1e-4 with a 4.8% warmup for BASE, "
                        + "5e-5 with 10% for LARGE -- and the 1e-5 at batch 16 elsewhere in the paper is "
                        + "the FUNSD fine-tuning setting. Recorded but not routed, since a reference "
                        + "batch size with no rate to scale would rescale the library default instead.")]
public partial class LayoutLMv3<T> : LayoutDocumentModelBase<T>, ILayoutDetector<T>, IDocumentQA<T>
{
    private readonly LayoutLMv3Options _options;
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
    private protected override string CheckpointPrefix => "layoutlmv3.";

    /// <inheritdoc/>
    private protected override bool TwoLayerHead => _options.Task != LayoutDocumentTask.TokenClassification || _options.UsesTwoLayerHead;

    /// <inheritdoc/>
    private protected override ITokenizer? TextTokenizer => _tokenizer;

    /// <inheritdoc/>
    private protected override int QuestionSeparators => 2;

    /// <inheritdoc/>
    private protected override double[] SeparatorBox => new double[4];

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
    /// Creates a LayoutLMv3 that runs an exported ONNX graph.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="onnxModelPath">Path to the ONNX file, with the inputs <c>input_ids</c>, <c>bbox</c>, <c>attention_mask</c>
    /// and <c>pixel_values</c> as Hugging Face exports them.</param>
    /// <param name="tokenizer">The tokenizer the graph was trained with.</param>
    /// <param name="options">Sizes and task of the exported model.</param>
    /// <param name="optimizer">Not used by an ONNX graph, which does not train.</param>
    /// <param name="lossFunction">The loss reported by the model (cross-entropy if null).</param>
    /// <exception cref="FileNotFoundException">The ONNX file doesn't exist.</exception>
    public LayoutLMv3(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ITokenizer tokenizer,
        LayoutLMv3Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), (options ?? new LayoutLMv3Options()).MaxGradNorm)
    {
        _options = options ?? new LayoutLMv3Options();
        Options = _options;
        if (string.IsNullOrWhiteSpace(onnxModelPath)) throw new ArgumentNullException(nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath)) throw new FileNotFoundException($"ONNX model file not found: {onnxModelPath}", onnxModelPath);
        Guard.NotNull(tokenizer);
        // Validated after the path checks, so a missing file is reported as one.
        _options.Validate();
        _tokenizer = tokenizer;
        _useNativeMode = false;
        ImageSize = _options.ImageSize;
        MaxSequenceLength = _options.MaxSequenceLength;
        _optimizer = optimizer ?? CreateDefaultOptimizer();
        OnnxModel = new OnnxModel<T>(onnxModelPath);
    }

    /// <summary>
    /// Creates a LayoutLMv3 that trains and predicts with this library's layers.
    /// </summary>
    /// <param name="architecture">The neural network architecture. Its <c>Layers</c>, when given, replace the whole network.</param>
    /// <param name="options">Sizes, task and pretrained folder; the defaults are LayoutLMv3-Base.</param>
    /// <param name="tokenizer">The tokenizer of the text. If null, the one in <see cref="LayoutDocumentOptions.PretrainedModelPath"/>;
    /// without either, the model takes token ids only.</param>
    /// <param name="optimizer">The optimizer (Adam at <see cref="LayoutDocumentOptions.LearningRate"/> if null).</param>
    /// <param name="lossFunction">The loss (cross-entropy if null).</param>
    public LayoutLMv3(
        NeuralNetworkArchitecture<T> architecture,
        LayoutLMv3Options? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), (options ?? new LayoutLMv3Options()).MaxGradNorm)
    {
        _options = options ?? new LayoutLMv3Options();
        _options.Validate();
        Options = _options;
        _useNativeMode = true;
        ImageSize = _options.ImageSize;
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
        yield return new LayoutLMv3EncoderLayer<T>(o.VocabSize, o.MaxPositionEmbeddings, o.MaxBoxPositionEmbeddings, o.CoordinateSize,
            o.ShapeSize, o.HiddenDim, o.IntermediateDim, o.NumLayers, o.NumHeads, o.PaddingTokenId, o.ImageSize, o.PatchSize, 3,
            o.RelativePositionBuckets, o.MaxRelativePosition, o.RelativeBoxBuckets, o.MaxRelativeBoxDistance, o.LayerNormEpsilon,
            o.DropoutRate, o.AttentionDropoutRate, o.TrainAttentionBias);
        // The official token classifier drops out before its head, and the two-layer head has dropout of its own.
        if (o.Task == LayoutDocumentTask.TokenClassification && TwoLayerHead && o.DropoutRate > 0) yield return new DropoutLayer<T>(o.DropoutRate);
        foreach (var layer in CreateHead(dropoutFirst: true)) yield return layer;
    }

    #region Input

    /// <summary>
    /// Joins token rows and page images into one tensor <c>[B, 5L + CSS]</c> that <c>Predict</c>, <c>Train</c> and a data
    /// loader take as one sample per row.
    /// </summary>
    /// <param name="rows">Token rows <c>[B, L, 5]</c>; shorter pages end in rows with <see cref="LayoutDocumentOptions.PaddingTokenId"/>.</param>
    /// <param name="documentImages">Raw page images <c>[B, 3, H, W]</c> with values from 0 to 1; they are resized and normalized here.</param>
    public Tensor<T> PackPage(Tensor<T> rows, Tensor<T> documentImages)
    {
        if (rows is null) throw new ArgumentNullException(nameof(rows));
        if (documentImages is null) throw new ArgumentNullException(nameof(documentImages));
        ValidateImageShape(documentImages);
        if (rows.Rank == 2) rows = Engine.Reshape(rows, new[] { 1, rows.Shape[0], rows.Shape[1] });
        if (rows.Rank != 3 || rows.Shape[2] != LayoutLMv3EncoderLayer<T>.RowWidth)
            throw new ArgumentException($"Expected token rows [B, L, 5]; got [{string.Join(", ", rows.Shape.ToArray())}].", nameof(rows));
        var image = EnsureBatchDimension(PreprocessDocument(EnsureBatchDimension(documentImages)));
        int batch = rows.Shape[0];
        if (image.Shape[0] != batch)
            throw new ArgumentException($"There are {batch} pages of text and {image.Shape[0]} images.", nameof(documentImages));
        var packed = Engine.TensorConcatenate(new[]
        {
            Engine.Reshape(rows, new[] { batch, rows.Length / batch }), Engine.Reshape(image, new[] { batch, image.Length / batch }),
        }, 1);
        if (!IsPackedPage(packed.Shape.ToArray()))
            throw new ArgumentException($"A page of {packed.Shape[1]} values can't be told from {MaxSequenceLength} token ids: use an ImageSize whose image has more values than MaxSequenceLength.", nameof(rows));
        return packed;
    }

    // Token ids never number more than MaxSequenceLength; a packed page has at least the image's values.
    private bool IsPackedPage(int[] shape) => shape.Length == 2 && shape[1] > MaxSequenceLength && shape[1] >= 3 * ImageSize * ImageSize;

    /// <inheritdoc/>
    private protected override Tensor<T> Prepare(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if ((_useNativeMode && Encoder is null) || !IsPackedPage(input.Shape.ToArray())) return base.Prepare(input);
        int batch = input.Shape[0], values = input.Shape[1] - (3 * ImageSize * ImageSize);
        if (values % 5 != 0) throw new ArgumentException($"A packed page has 5L + {3 * ImageSize * ImageSize} values; got {input.Shape[1]}.", nameof(input));
        if (values > 0) CheckRows(Engine.Reshape(Engine.TensorSlice(input, new[] { 0, 0 }, new[] { batch, values }), new[] { batch, values / 5, 5 }));
        return input;
    }

    /// <inheritdoc/>
    public void ValidateInputShape(Tensor<T> documentImage) => ValidateImageShape(documentImage);

    /// <inheritdoc/>
    protected override Tensor<T> ApplyDefaultPreprocessing(Tensor<T> rawImage)
    {
        var image = EnsureBatchDimension(rawImage);
        if (image.Shape[2] != ImageSize || image.Shape[3] != ImageSize)
            image = Engine.Interpolate(image, new[] { ImageSize, ImageSize }, InterpolateMode.Bilinear, alignCorners: false);
        // LayoutLMv3's image processor normalizes every channel with mean 0.5 and std 0.5.
        return DocumentTensorOps.NormalizeChannels(Engine, image, DocumentTensorOps.HalfStatistics, DocumentTensorOps.HalfStatistics);
    }

    #endregion

    /// <inheritdoc/>
    private protected override Tensor<T> RunGraph(Tensor<T> prepared)
    {
        if (!IsPackedPage(prepared.Shape.ToArray()))
            throw new ArgumentException("The exported graph reads text and image together: pass a page from PackPage.", nameof(prepared));
        int batch = prepared.Shape[0], pixels = 3 * ImageSize * ImageSize, tokens = (prepared.Shape[1] - pixels) / 5;
        var inputs = GraphInputs(Engine.Reshape(Engine.TensorSlice(prepared, new[] { 0, 0 }, new[] { batch, 5 * tokens }), new[] { batch, tokens, 5 }));
        inputs["pixel_values"] = Engine.Reshape(Engine.TensorSlice(prepared, new[] { 0, 5 * tokens }, new[] { batch, pixels }),
            new[] { batch, 3, ImageSize, ImageSize });
        return GraphScores(inputs);
    }

    #region Pages

    /// <inheritdoc/>
    private protected override Tensor<T> ScoreRows(Tensor<T> rows, Tensor<T>? documentImage) =>
        documentImage is null ? Predict(rows) : EncodeMultimodal(rows, documentImage);

    /// <summary>
    /// The model's scores for token rows and a raw page image read together, as in the paper (Section 2.1).
    /// </summary>
    /// <param name="textRows">Token rows <c>[B, L, 5]</c> or <c>[L, 5]</c>.</param>
    /// <param name="documentImage">Raw page images <c>[B, 3, H, W]</c> or <c>[3, H, W]</c>.</param>
    public Tensor<T> EncodeMultimodal(Tensor<T> textRows, Tensor<T> documentImage) => Predict(PackPage(textRows, documentImage));

    /// <summary>
    /// The encoder's hidden states <c>[B, S, hidden]</c> for any input <c>Predict</c> takes: the tokens, then the image's [CLS]
    /// and patches.
    /// </summary>
    public Tensor<T> EncodeDocument(Tensor<T> documentImage) => HiddenStates(documentImage);

    /// <inheritdoc/>
    public DocumentLayoutResult<T> DetectLayout(Tensor<T> documentImage) => DetectLayout(documentImage, 0.5);

    /// <inheritdoc/>
    /// <remarks>The paper detects regions with a Cascade R-CNN on this encoder's image features; this class has no
    /// such detector.</remarks>
    public DocumentLayoutResult<T> DetectLayout(Tensor<T> documentImage, double confidenceThreshold) => throw RegionsNotLocated("LayoutLMv3");

    /// <inheritdoc/>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question) => throw WordsNeeded("LayoutLMv3");

    /// <inheritdoc/>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question, int maxAnswerLength, double temperature = 0.0) =>
        throw WordsNeeded("LayoutLMv3");

    /// <inheritdoc/>
    public IEnumerable<DocumentQAResult<T>> AnswerQuestions(Tensor<T> documentImage, IEnumerable<string> questions) => throw WordsNeeded("LayoutLMv3");

    /// <inheritdoc/>
    public Dictionary<string, DocumentQAResult<T>> ExtractFields(Tensor<T> documentImage, IEnumerable<string> fieldPrompts) =>
        throw WordsNeeded("LayoutLMv3");

    #endregion

    /// <inheritdoc/>
    public string GetModelSummary()
    {
        var o = _options;
        return string.Join(Environment.NewLine,
            "=== LayoutLMv3 ===",
            $"Mode: {(_useNativeMode ? "native" : "ONNX")}",
            $"Task: {o.Task}",
            $"Encoder: {o.NumLayers} layers, {o.NumHeads} heads, width {o.HiddenDim}, feed-forward {o.IntermediateDim}",
            $"Text: {o.VocabSize} ids, up to {o.MaxSequenceLength} tokens",
            $"Image: {o.ImageSize} x {o.ImageSize} in patches of {o.PatchSize}",
            $"Parameters: {(_useNativeMode ? ParameterCount.ToString(System.Globalization.CultureInfo.InvariantCulture) : "in the ONNX graph")}");
    }

    /// <inheritdoc/>
    protected override Tensor<T> ApplyDefaultPostprocessing(Tensor<T> modelOutput) => Engine.Softmax(modelOutput, -1);

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        Name = "LayoutLMv3",
        Description = "LayoutLMv3 document understanding model with unified text and image pre-training",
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
            { "image_size", ImageSize },
            { "patch_size", _options.PatchSize },
            { "num_classes", _options.NumClasses },
            { "use_native_mode", _useNativeMode },
        },
        ModelDataProvider = () => SafeSerialize(),
    };
}
