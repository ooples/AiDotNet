using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Document.Interfaces;
using AiDotNet.Document.Options;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using Microsoft.ML.OnnxRuntime;
using AiDotNet.Validation;

namespace AiDotNet.Document.LayoutAware;

/// <summary>
/// LayoutLM (v1) neural network for document understanding with layout-aware pre-training.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// LayoutLM is the first generation of Microsoft's layout-aware document understanding models.
/// It combines text embeddings with 2D position embeddings to jointly model text and layout.
/// </para>
/// <para>
/// <b>For Beginners:</b> LayoutLM understands documents by learning from both:
/// 1. The text content (what the words say)
/// 2. The layout structure (where words are positioned on the page)
///
/// Unlike LayoutLMv2/v3, this version does NOT use visual features (images),
/// making it lighter but less powerful for visually-rich documents.
///
/// Example usage:
/// <code>
/// var model = new LayoutLM&lt;float&gt;(architecture, tokenizer);
/// var embeddings = model.EncodeDocument(documentText, boundingBoxes);
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "LayoutLM: Pre-training of Text and Layout for Document Image Understanding" (KDD 2020)
/// https://arxiv.org/abs/1912.13318
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("LayoutLM: Pre-training of Text and Layout for Document Image Understanding", "https://doi.org/10.1145/3394486.3403172", Year = 2020, Authors = "Yiheng Xu, Minghao Li, Lei Cui, Shaohan Huang, Furu Wei, Ming Zhou")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 5e-5, ReferenceBatchSize = 16,
                MinLearningRate = 0, DecayRate = 1.0,
                Schedule = LearningRateSchedulerType.Polynomial,
                Source = "Xu et al. 2020, Sec. 3: the Adam optimizer with an initial learning rate of "
                        + "5e-5 and a linear decay schedule, trained for 100 epochs at a batch size of "
                        + "16. The linear decay is declared as a polynomial schedule of power 1, which "
                        + "is the same curve.")]
public partial class LayoutLM<T> : DocumentNeuralNetworkBase<T>, ILayoutDetector<T>
{
    private readonly LayoutLMOptions _options;

    #region Fields

    private readonly bool _useNativeMode;
    private readonly InferenceSession? _onnxSession;
    private readonly ITokenizer _tokenizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly int _hiddenDim;
    private readonly int _numLayers;
    private readonly int _numHeads;
    private readonly int _vocabSize;
    private readonly int _maxPosition2D;
    private readonly int _numClasses;

    // Native mode layers
    private readonly List<ILayer<T>> _embeddingLayers = [];
    private readonly List<ILayer<T>> _transformerLayers = [];
    private readonly List<ILayer<T>> _classificationLayers = [];

    // The word / 1D-position / 2D-layout embedding tables used to be six model fields here. They
    // are now inside the LayoutEmbeddingLayer at the front of the stack, where the forward pass
    // actually reads them -- see LayerHelper.CreateDefaultLayoutLMLayers.

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override DocumentType SupportedDocumentTypes => DocumentType.All;

    /// <inheritdoc/>
    public override bool RequiresOCR => true;

    /// <inheritdoc/>
    public int ExpectedImageSize => 0; // LayoutLM v1 doesn't use images

    /// <inheritdoc/>
    public IReadOnlyList<LayoutElementType> SupportedElementTypes { get; } =
    [
        LayoutElementType.Text,
        LayoutElementType.Title,
        LayoutElementType.List,
        LayoutElementType.Table,
        LayoutElementType.Figure,
        LayoutElementType.FormField
    ];

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a LayoutLM model using a pre-trained ONNX model for inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="tokenizer">Tokenizer for text processing.</param>
    /// <param name="numClasses">Number of output classes (default: 7 for FUNSD).</param>
    /// <param name="maxSequenceLength">Maximum sequence length (default: 512).</param>
    /// <param name="hiddenDim">Hidden dimension (default: 768 for base).</param>
    /// <param name="numLayers">Number of transformer layers (default: 12).</param>
    /// <param name="numHeads">Number of attention heads (default: 12).</param>
    /// <param name="vocabSize">Vocabulary size (default: 30522 for BERT).</param>
    /// <param name="maxPosition2D">Max 2D position value (default: 1024).</param>
    /// <param name="optimizer">Optimizer for training (optional).</param>
    /// <param name="lossFunction">Loss function (optional).</param>
    public LayoutLM(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ITokenizer tokenizer,
        LayoutLMOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new LayoutLMOptions();
        Options = _options;

        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentNullException(nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}", onnxModelPath);

        Guard.NotNull(tokenizer);
        _tokenizer = tokenizer;
        _useNativeMode = false;
        // Validated after the path checks so a missing model file reports itself
        // as FileNotFoundException rather than being pre-empted by the options.
        _options.Validate();

        _numClasses = _options.NumClasses;
        _hiddenDim = _options.HiddenDim;
        _numLayers = _options.NumLayers;
        _numHeads = _options.NumHeads;
        _vocabSize = _options.VocabSize;
        _maxPosition2D = _options.MaxPosition2D;
        // Paper-faithful LR per Xu et al. 2020 KDD §4.1 ("LayoutLM"): AdamW with
        // peak LR=5e-5, linear warmup, weight decay 0.01. The framework default
        // (LR=1e-3) is BERT-pretraining-from-scratch territory and diverges
        // immediately on fine-tuning-scale models with random init.
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = 5e-5 });

        MaxSequenceLength = _options.MaxSequenceLength;

        _onnxSession = new InferenceSession(onnxModelPath);

        InitializeLayers();
    }

    /// <summary>
    /// Creates a LayoutLM model using native layers for training and inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="tokenizer">Tokenizer for text processing (optional).</param>
    /// <param name="numClasses">Number of output classes (default: 7 for FUNSD).</param>
    /// <param name="maxSequenceLength">Maximum sequence length (default: 512).</param>
    /// <param name="hiddenDim">Hidden dimension (default: 768 for base).</param>
    /// <param name="numLayers">Number of transformer layers (default: 12).</param>
    /// <param name="numHeads">Number of attention heads (default: 12).</param>
    /// <param name="vocabSize">Vocabulary size (default: 30522 for BERT).</param>
    /// <param name="maxPosition2D">Max 2D position value (default: 1024).</param>
    /// <param name="optimizer">Optimizer for training (optional).</param>
    /// <param name="lossFunction">Loss function (optional).</param>
    /// <remarks>
    /// <para>
    /// <b>Default Configuration (LayoutLM-Base from KDD 2020):</b>
    /// - Architecture: BERT-base with 2D position embeddings
    /// - Hidden dimension: 768
    /// - Layers: 12, Heads: 12
    /// - 2D position range: 0-1024 (normalized coordinates)
    /// </para>
    /// </remarks>
    public LayoutLM(
        NeuralNetworkArchitecture<T> architecture,
        LayoutLMOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new LayoutLMOptions();
        _options.Validate();
        Options = _options;

        _useNativeMode = true;
        _numClasses = _options.NumClasses;
        _hiddenDim = _options.HiddenDim;
        _numLayers = _options.NumLayers;
        _numHeads = _options.NumHeads;
        _vocabSize = _options.VocabSize;
        _maxPosition2D = _options.MaxPosition2D;
        // Paper-faithful LR per Xu et al. 2020 KDD §4.1 ("LayoutLM"): AdamW with
        // peak LR=5e-5, linear warmup, weight decay 0.01. The framework default
        // (LR=1e-3) is BERT-pretraining-from-scratch territory and diverges
        // immediately on fine-tuning-scale models with random init.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = 5e-5 });

        MaxSequenceLength = _options.MaxSequenceLength;

        _tokenizer = tokenizer ?? LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.OPT);

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode)
        {
            return;
        }

        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
            return;
        }

        Layers.AddRange(LayerHelper<T>.CreateDefaultLayoutLMLayers(
            hiddenDim: _hiddenDim,
            numLayers: _numLayers,
            numHeads: _numHeads,
            vocabSize: _vocabSize,
            maxSequenceLength: MaxSequenceLength,
            numClasses: _numClasses,
            maxPosition2D: _maxPosition2D));
    }

    #endregion

    #region ILayoutDetector Implementation

    /// <inheritdoc/>
    public DocumentLayoutResult<T> DetectLayout(Tensor<T> documentImage)
    {
        return DetectLayout(documentImage, 0.5);
    }

    /// <inheritdoc/>
    public DocumentLayoutResult<T> DetectLayout(Tensor<T> documentImage, double confidenceThreshold)
    {
        // LayoutLM v1 requires OCR input, not raw images
        // This is a simplified implementation that works with pre-extracted features
        var startTime = DateTime.UtcNow;

        var output = _useNativeMode
            ? Forward(documentImage)
            : RunOnnxInference(documentImage);

        var result = ParseLayoutOutput(output, confidenceThreshold);

        return new DocumentLayoutResult<T>
        {
            Regions = result.Regions,
            ReadingOrder = result.ReadingOrder,
            ProcessingTimeMs = (DateTime.UtcNow - startTime).TotalMilliseconds
        };
    }

    private DocumentLayoutResult<T> ParseLayoutOutput(Tensor<T> output, double threshold)
    {
        int numClasses = output.Shape.Length > 1 ? output.Shape[1] : _numClasses;
        var (rows, classes, scores) = DocumentTensorOps.ForegroundRows(Engine, output, numClasses, NumOps.FromDouble(threshold));
        var regions = rows.Select((i, k) => new LayoutRegion<T>
        {
            ElementType = (LayoutElementType)Math.Min(classes[k], (int)LayoutElementType.Other),
            Confidence = scores[k],
            Index = i,
            BoundingBox = Vector<T>.Empty()
        }).ToList();

        return new DocumentLayoutResult<T>
        {
            Regions = regions
        };
    }

    #endregion

    #region IDocumentModel Implementation

    /// <inheritdoc/>
    public Tensor<T> EncodeDocument(Tensor<T> documentImage)
    {
        return _useNativeMode ? Forward(documentImage) : RunOnnxInference(documentImage);
    }

    /// <inheritdoc/>
    public void ValidateInputShape(Tensor<T> documentImage)
    {
        // LayoutLM works with text+bbox, not raw images
    }

    /// <inheritdoc/>
    public string GetModelSummary()
    {
        var sb = new System.Text.StringBuilder();
        sb.AppendLine("LayoutLM (v1) Model Summary");
        sb.AppendLine("===========================");
        sb.AppendLine($"Mode: {(_useNativeMode ? "Native (Trainable)" : "ONNX (Inference)")}");
        sb.AppendLine($"Architecture: BERT-base with 2D position embeddings");
        sb.AppendLine($"Hidden Dimension: {_hiddenDim}");
        sb.AppendLine($"Number of Layers: {_numLayers}");
        sb.AppendLine($"Attention Heads: {_numHeads}");
        sb.AppendLine($"Vocabulary Size: {_vocabSize}");
        sb.AppendLine($"Max Sequence Length: {MaxSequenceLength}");
        sb.AppendLine($"Max 2D Position: {_maxPosition2D}");
        sb.AppendLine($"Number of Classes: {_numClasses}");
        sb.AppendLine($"Uses Visual Features: No");
        sb.AppendLine($"Total Layers: {Layers.Count}");
        return sb.ToString();
    }

    #endregion

    #region Preprocessing

    /// <summary>
    /// Applies LayoutLM's industry-standard preprocessing: pass-through (works with pre-tokenized input).
    /// </summary>
    /// <remarks>
    /// LayoutLM v1 (Microsoft paper) works primarily with pre-tokenized text and bounding boxes.
    /// </remarks>
    protected override Tensor<T> ApplyDefaultPreprocessing(Tensor<T> rawImage)
    {
        return rawImage; // LayoutLM v1 works with pre-tokenized input
    }

    /// <summary>
    /// Applies LayoutLM's industry-standard postprocessing: softmax over class dimension.
    /// </summary>
    protected override Tensor<T> ApplyDefaultPostprocessing(Tensor<T> modelOutput)
    {
        return ApplySoftmax(modelOutput);
    }

    private Tensor<T> ApplySoftmax(Tensor<T> input)
    {
        return Engine.Softmax(input, -1);
    }

    #endregion

    #region Serialization

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "LayoutLM",
            Description = "LayoutLM v1 with text and 2D position embeddings (KDD 2020)",
            FeatureCount = _hiddenDim,
            Complexity = _numLayers,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "hidden_dim", _hiddenDim },
                { "num_layers", _numLayers },
                { "num_heads", _numHeads },
                { "vocab_size", _vocabSize },
                { "max_sequence_length", MaxSequenceLength },
                { "max_position_2d", _maxPosition2D },
                { "num_classes", _numClasses },
                { "use_native_mode", _useNativeMode }
            },
            ModelDataProvider = () => SafeSerialize()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    #endregion

    #region NeuralNetworkBase Implementation

    /// <summary>
    /// The pad token's rows (token id 0, BERT's and LayoutLM's <c>pad_token_id</c>) as a key-padding mask, so the
    /// encoder ignores them as HF's <c>attention_mask</c> does: appending padding rows leaves the real tokens' outputs
    /// unchanged. Rows are <c>(token id, x0, y0, x1, y1)</c> (<c>[seq, 5]</c> or <c>[batch, seq, 5]</c>) or bare ids.
    /// Null when nothing is padded and no plan is traced, so an unpadded input takes the unmasked attention.
    /// </summary>
    private protected override Tensor<T>? KeyPaddingMask(Tensor<T> input)
    {
        if (input.Rank < 1) return null;
        bool packed = input.Rank >= 2 && input.Shape[input.Rank - 1] == 5;
        int width = packed ? 5 : 1;
        int tokens = input.Length / width;
        double[] Mask(Tensor<T> rows)
        {
            var values = rows.Cast<double>().ToArray();
            var mask = new double[tokens];
            for (int i = 0; i < tokens; i++) mask[i] = values[i * width] != PadTokenId ? 1.0 : 0.0;
            return mask;
        }

        // A plan being traced also serves later inputs, which may be padded where this one is not.
        bool tracing = AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive;
        if (!tracing && !Mask(input).Contains(0.0)) return null;
        int seq = packed ? input.Shape[input.Rank - 2] : input.Shape[input.Rank - 1];
        return LayoutSpatialAttentionBias.FromValues("LayoutKeyPaddingMask", input, new[] { tokens / seq, seq }, Mask);
    }

    /// <summary>LayoutLM's (BERT's) pad token id.</summary>
    private const int PadTokenId = 0;

    /// <inheritdoc/>
    private protected override bool AcceptsPackedLayoutRows => _options.PackedLayoutRows;

    /// <inheritdoc/>
    private protected override bool TokenInputFeedsLayers => true;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (!_useNativeMode) return RunOnnxInference(input);
        return Forward(IsTokenSequenceInput(input) ? AsTokenGrid(input) : input);
    }

    // UpdateParameters applied a GRADIENT STEP, but its one-argument form is the value setter and every caller passes values -- the override corrupted the model. Removed under AIDN082.

    /// <summary>
    /// Parameters cannot be written while the model is backed by a loaded ONNX graph: the weights
    /// belong to that graph, not to this instance.
    /// </summary>
    /// <remarks>
    /// Replaces a hand-written throw that used to sit inside UpdateParameters. The base checks this
    /// on every mutating entry point rather than the one member the throw happened to guard, and
    /// reading -- ParameterCount and GetParameters -- stays available either way.
    /// </remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    private Vector<T> CollectGradients()
    {
        var grads = new List<T>();
        foreach (var layer in Layers)
            grads.AddRange(layer.GetParameterGradients());
        return new Vector<T>([.. grads]);
    }

    #endregion

    #region Disposal

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
            _onnxSession?.Dispose();
        base.Dispose(disposing);
    }

    #endregion
}
