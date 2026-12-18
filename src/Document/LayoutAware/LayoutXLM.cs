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
/// LayoutXLM neural network for multilingual document understanding.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// LayoutXLM extends LayoutLMv2 to support multilingual documents by using XLM-RoBERTa
/// as the text backbone and training on documents from multiple languages.
/// </para>
/// <para>
/// <b>For Beginners:</b> LayoutXLM understands documents in many languages:
/// 1. Supports 53 languages out-of-the-box
/// 2. Can handle mixed-language documents
/// 3. Zero-shot cross-lingual transfer (train on one language, test on another)
///
/// Key features:
/// - XLM-RoBERTa multilingual text encoder
/// - Visual backbone (ResNeXt-FPN) for image features
/// - Language-agnostic layout understanding
/// - Pre-trained on XFUND dataset (7 languages)
///
/// Example usage:
/// <code>
/// var model = new LayoutXLM&lt;float&gt;(architecture);
/// var result = model.DetectLayout(multilingualDocumentImage);
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "LayoutXLM: Multimodal Pre-training for Multilingual Visually-rich Document Understanding" (ACL 2022)
/// https://arxiv.org/abs/2104.08836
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
[RankRoutedInputDomain(2, 5)]
[ResearchPaper("LayoutXLM: Multimodal Pre-training for Multilingual Visually-rich Document Understanding", "https://doi.org/10.48550/arXiv.2104.08836", Year = 2022, Authors = "Yiheng Xu, Tengchao Lv, Lei Cui, Guoxin Wang, Yijuan Lu, Dinei Florencio, Cha Zhang, Furu Wei")]
public partial class LayoutXLM<T> : DocumentNeuralNetworkBase<T>, ILayoutDetector<T>, IDocumentQA<T>
{
    private readonly LayoutXLMOptions _options;

    #region Fields

    private readonly bool _useNativeMode;
    private readonly InferenceSession? _onnxSession;
    private readonly ITokenizer _tokenizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly int _hiddenDim;
    private readonly int _numLayers;
    private readonly int _numHeads;
    private readonly int _vocabSize;
    private readonly int _numClasses;
    private readonly int _visualBackboneChannels;
    private readonly int _numLanguages;

    // Native mode layers
    private readonly List<ILayer<T>> _visualBackboneLayers = [];
    private readonly List<ILayer<T>> _textEmbeddingLayers = [];
    private readonly List<ILayer<T>> _transformerLayers = [];
    private readonly List<ILayer<T>> _outputLayers = [];

    // The visual token grid of the last visual stream, for the visual tokens' boxes in the spatial bias.
    private int _visualGridH;
    private int _visualGridW;

    // Learnable embeddings

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override DocumentType SupportedDocumentTypes => DocumentType.All;

    /// <inheritdoc/>
    public override bool RequiresOCR => true;

    /// <inheritdoc/>
    public int ExpectedImageSize => ImageSize;

    /// <summary>
    /// Gets the number of languages supported.
    /// </summary>
    public int NumLanguages => _numLanguages;

    /// <inheritdoc/>
    public IReadOnlyList<LayoutElementType> SupportedElementTypes { get; } =
    [
        LayoutElementType.Text,
        LayoutElementType.Title,
        LayoutElementType.List,
        LayoutElementType.Table,
        LayoutElementType.Figure,
        LayoutElementType.Caption,
        LayoutElementType.Header,
        LayoutElementType.Footer,
        LayoutElementType.FormField
    ];

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a LayoutXLM model using a pre-trained ONNX model for inference.
    /// </summary>
    public LayoutXLM(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ITokenizer tokenizer,
        LayoutXLMOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new LayoutXLMOptions();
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
        _visualBackboneChannels = _options.VisualBackboneChannels;
        _numLanguages = _options.NumLanguages;
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        ImageSize = _options.ImageSize;
        MaxSequenceLength = _options.MaxSequenceLength;

        _onnxSession = new InferenceSession(onnxModelPath);

        InitializeLayers();
    }

    /// <summary>
    /// Creates a LayoutXLM model using native layers for training and inference.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Default Configuration (LayoutXLM-Base from ACL 2022):</b>
    /// - Text encoder: XLM-RoBERTa-base architecture
    /// - Visual backbone: ResNeXt-101 FPN
    /// - Hidden dimension: 768
    /// - Layers: 12, Heads: 12
    /// - Vocabulary: 250,002 tokens (multilingual)
    /// - Supports: 53 languages
    /// </para>
    /// </remarks>
    public LayoutXLM(
        NeuralNetworkArchitecture<T> architecture,
        LayoutXLMOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new LayoutXLMOptions();
        _options.Validate();
        Options = _options;

        _useNativeMode = true;
        _numClasses = _options.NumClasses;
        _hiddenDim = _options.HiddenDim;
        _numLayers = _options.NumLayers;
        _numHeads = _options.NumHeads;
        _vocabSize = _options.VocabSize;
        _visualBackboneChannels = _options.VisualBackboneChannels;
        _numLanguages = _options.NumLanguages;
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        ImageSize = _options.ImageSize;
        MaxSequenceLength = _options.MaxSequenceLength;

        _tokenizer = tokenizer ?? LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.OPT);

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Number of layers in <see cref="Layers"/> that form the ResNeXt-FPN visual backbone
    /// (Conv7×7 → BN → MaxPool → Conv3×3 → visual-projection Dense). The text-only
    /// inference path skips this prefix and starts at the XLM-RoBERTa token-embedding
    /// layer; the full multimodal path runs the visual stream and concatenates with the
    /// text stream at the transformer entry — both code paths are paper-explicit per
    /// Xu et al. ACL 2022 §3.1 (which inherits LayoutLMv2's dual-stream design from
    /// Xu et al. 2020 §3.1).
    /// </summary>
    private const int VisualBackbonePrefixLength = 5;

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

        Layers.AddRange(LayerHelper<T>.CreateDefaultLayoutXLMLayers(
            hiddenDim: _hiddenDim,
            numLayers: _numLayers,
            numHeads: _numHeads,
            vocabSize: _vocabSize,
            imageSize: ImageSize,
            visualBackboneChannels: _visualBackboneChannels,
            numClasses: _numClasses));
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
        ValidateImageShape(documentImage);
        var startTime = DateTime.UtcNow;

        var preprocessed = PreprocessDocument(documentImage);
        var output = _useNativeMode ? Forward(preprocessed) : RunOnnxInference(preprocessed);

        var regions = ParseLayoutOutput(output, confidenceThreshold);

        return new DocumentLayoutResult<T>
        {
            Regions = regions,
            ProcessingTimeMs = (DateTime.UtcNow - startTime).TotalMilliseconds
        };
    }

    private List<LayoutRegion<T>> ParseLayoutOutput(Tensor<T> output, double threshold)
    {
        int numClasses = output.Shape.Length > 1 ? output.Shape[1] : _numClasses;
        var (rows, classes, scores) = DocumentTensorOps.ForegroundRows(Engine, output, numClasses, NumOps.FromDouble(threshold));
        return rows.Select((i, k) => new LayoutRegion<T>
        {
            ElementType = (LayoutElementType)Math.Min(classes[k], (int)LayoutElementType.Other),
            Confidence = scores[k],
            Index = i,
            BoundingBox = Vector<T>.Empty()
        }).ToList();
    }

    #endregion

    #region IDocumentQA Implementation

    /// <inheritdoc/>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question)
    {
        return AnswerQuestion(documentImage, question, 64, 0.0);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Extractive: the answer is the best start/end span (BERT-style decoding), which involves no sampling, so
    /// <paramref name="temperature"/> does not apply. <paramref name="maxAnswerLength"/> bounds the span.
    /// </remarks>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question, int maxAnswerLength, double temperature = 0.0)
    {
        ValidateImageShape(documentImage);
        var startTime = DateTime.UtcNow;

        var preprocessed = PreprocessDocument(documentImage);
        var output = _useNativeMode ? Forward(preprocessed) : RunOnnxInference(preprocessed);

        // Extract answer using start/end logits from model output
        var (answer, confidence) = ExtractAnswer(output, maxAnswerLength);

        return new DocumentQAResult<T>
        {
            Answer = answer,
            Confidence = confidence,
            Question = question,
            ProcessingTimeMs = (DateTime.UtcNow - startTime).TotalMilliseconds
        };
    }

    /// <summary>
    /// Extracts answer from model output using extractive QA approach.
    /// </summary>
    /// <remarks>
    /// LayoutXLM outputs token-level predictions. For QA, we find the span
    /// with highest start and end logits within the max answer length.
    /// </remarks>
    private (string answer, T confidence) ExtractAnswer(Tensor<T> output, int maxAnswerLength)
    {
        // The first and second hidden values are the start/end logits; the span's greedy tokens are the answer.
        int hiddenDim = output.Shape.Length > 1 ? output.Shape[1] : _hiddenDim;
        var (tokens, confidence) = DocumentTensorOps.SpanAnswer(Engine, output, hiddenDim, _vocabSize, maxAnswerLength);
        string answer = DecodeTokensToText(tokens);
        return (string.IsNullOrEmpty(answer) ? "[No answer found]" : answer, confidence);
    }

    /// <summary>
    /// Decodes token IDs to text using BERT-style vocabulary.
    /// </summary>
    private static string DecodeTokensToText(List<int> tokens)
    {
        if (tokens.Count == 0) return string.Empty;

        var sb = new System.Text.StringBuilder();
        foreach (int token in tokens)
        {
            // BERT vocabulary mapping (simplified)
            char c = token switch
            {
                >= 1000 and <= 1031 => (char)(token - 1000 + 32),  // Space, punctuation
                >= 1032 and <= 1057 => (char)(token - 1032 + 65),  // A-Z
                >= 1058 and <= 1083 => (char)(token - 1058 + 97),  // a-z
                >= 103 and <= 125 => (char)(token - 103 + 48),     // Digits
                >= 126 and <= 151 => (char)(token - 126 + 65),     // A-Z
                >= 152 and <= 177 => (char)(token - 152 + 97),     // a-z
                _ => (char)((token % 95) + 32) // Fallback to printable ASCII
            };
            sb.Append(c);
        }

        return sb.ToString();
    }

    /// <inheritdoc/>
    public IEnumerable<DocumentQAResult<T>> AnswerQuestions(Tensor<T> documentImage, IEnumerable<string> questions)
    {
        foreach (var q in questions)
            yield return AnswerQuestion(documentImage, q);
    }

    /// <inheritdoc/>
    public Dictionary<string, DocumentQAResult<T>> ExtractFields(Tensor<T> documentImage, IEnumerable<string> fieldPrompts)
    {
        var results = new Dictionary<string, DocumentQAResult<T>>();
        foreach (var field in fieldPrompts)
            results[field] = AnswerQuestion(documentImage, $"What is the {field}?");
        return results;
    }

    #endregion

    #region IDocumentModel Implementation

    /// <inheritdoc/>
    public Tensor<T> EncodeDocument(Tensor<T> documentImage)
    {
        ValidateImageShape(documentImage);
        var preprocessed = PreprocessDocument(documentImage);
        return _useNativeMode ? Forward(preprocessed) : RunOnnxInference(preprocessed);
    }

    /// <inheritdoc/>
    public void ValidateInputShape(Tensor<T> documentImage)
    {
        ValidateImageShape(documentImage);
    }

    /// <inheritdoc/>
    public string GetModelSummary()
    {
        var sb = new System.Text.StringBuilder();
        sb.AppendLine("LayoutXLM Model Summary");
        sb.AppendLine("=======================");
        sb.AppendLine($"Mode: {(_useNativeMode ? "Native (Trainable)" : "ONNX (Inference)")}");
        sb.AppendLine($"Architecture: XLM-RoBERTa + ResNeXt-FPN visual backbone");
        sb.AppendLine($"Hidden Dimension: {_hiddenDim}");
        sb.AppendLine($"Number of Layers: {_numLayers}");
        sb.AppendLine($"Attention Heads: {_numHeads}");
        sb.AppendLine($"Vocabulary Size: {_vocabSize}");
        sb.AppendLine($"Visual Backbone Channels: {_visualBackboneChannels}");
        sb.AppendLine($"Languages Supported: {_numLanguages}");
        sb.AppendLine($"Image Size: {ImageSize}x{ImageSize}");
        sb.AppendLine($"Max Sequence Length: {MaxSequenceLength}");
        sb.AppendLine($"Number of Classes: {_numClasses}");
        sb.AppendLine($"Multilingual: Yes");
        sb.AppendLine($"Total Layers: {Layers.Count}");
        return sb.ToString();
    }

    #endregion

    #region Preprocessing

    /// <summary>
    /// Applies LayoutXLM's industry-standard preprocessing: ImageNet normalization.
    /// </summary>
    /// <remarks>
    /// LayoutXLM (Microsoft paper) is the multilingual version of LayoutLMv2, using same ImageNet normalization.
    /// </remarks>
    protected override Tensor<T> ApplyDefaultPreprocessing(Tensor<T> rawImage)
        => DocumentTensorOps.NormalizeChannels(Engine, EnsureBatchDimension(rawImage),
            DocumentTensorOps.ImageNetMean, DocumentTensorOps.ImageNetStd);

    /// <summary>
    /// Applies LayoutXLM's industry-standard postprocessing: pass-through (multilingual outputs are already final).
    /// </summary>
    protected override Tensor<T> ApplyDefaultPostprocessing(Tensor<T> modelOutput) => modelOutput;

    #endregion

    #region Serialization

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        // LayoutXLM has a very large embedding layer (250K+ vocab × 768 hidden dim = 192M+ params).
        // Serializing all parameters to a byte array in GetModelMetadata would require ~1.5 GB of memory.
        // Use file-based Save/Load for model persistence instead.
        long totalParams = 0;
        foreach (var layer in Layers)
            totalParams += layer.GetParameters().Length;

        return new ModelMetadata<T>
        {
            Name = "LayoutXLM",
            Description = "LayoutXLM for multilingual document understanding (ACL 2022)",
            FeatureCount = _hiddenDim,
            Complexity = _numLayers,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "hidden_dim", _hiddenDim },
                { "num_layers", _numLayers },
                { "num_heads", _numHeads },
                { "vocab_size", _vocabSize },
                { "image_size", ImageSize },
                { "visual_backbone_channels", _visualBackboneChannels },
                { "num_classes", _numClasses },
                { "num_languages", _numLanguages },
                { "use_native_mode", _useNativeMode },
                { "total_parameters", totalParams }
            },
            ModelDataProvider = () => totalParams > 50_000_000 ? Array.Empty<byte>() : this.Serialize()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    #endregion

    #region NeuralNetworkBase Implementation

    /// <inheritdoc/>
    private protected override bool AcceptsPackedLayoutRows => _options.PackedLayoutRows;

    /// <inheritdoc/>
    /// <remarks>
    /// Per Xu et al. ACL 2022 §3.1, LayoutXLM (and its LayoutLMv2 backbone) admits two
    /// paper-explicit operating modes:
    /// <list type="bullet">
    ///   <item>Full multimodal (<paramref name="input"/> is a rank-3/4 image tensor):
    ///         the ResNeXt-FPN visual backbone produces visual tokens that are
    ///         concatenated with the text-token sequence at the transformer entry.</item>
    ///   <item>Text-only (<paramref name="input"/> is a rank-1/2 token-id tensor):
    ///         the visual stream is skipped entirely — the original paper's MVLM
    ///         pre-training objective explicitly masks the visual stream, and the
    ///         downstream text-understanding fine-tunes (§4.2) run the same text-only
    ///         path. The XLM-RoBERTa embedding stack at <c>VisualBackbonePrefixLength</c>
    ///         is the entry point.</item>
    /// </list>
    /// We route by rank rather than by an explicit modality flag because that mirrors
    /// the HuggingFace LayoutLMv2/XLM call surface: a single forward that infers the
    /// modality from the supplied tensor's shape.
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        if (!_useNativeMode)
        {
            // ONNX models bake the modality into their compiled graph; defer all routing
            // decisions to the ONNX runtime instead of second-guessing on the .NET side.
            var preprocessed = PreprocessDocument(input);
            return RunOnnxInference(preprocessed);
        }

        // Text-only path: rank-1 [seq] or rank-2 [batch, seq] token-id tensors (or packed
        // [seq, 5] / [batch, seq, 5] layout rows) enter at
        // the XLM-RoBERTa embedding layer; the upstream Conv visual backbone is bypassed
        // since there is no image to encode (paper §3.1, §4.2).
        if (IsTokenSequenceInput(input))
        {
            return RunMultimodal(AsTokenGrid(input), null);
        }

        // Image-only path: normalize the image and run the real visual stream (backbone -> visual
        // tokens) through the transformer — NOT the base linear chain, which would feed the visual
        // backbone output into the text embedding layer.
        var preprocessedImage = PreprocessDocument(input);
        return RunMultimodal(null, preprocessedImage);
    }

    // Layer roles in CreateDefaultLayoutXLMLayers order: [0..VisualBackbonePrefixLength) = visual
    // backbone (conv/BN/pool + a final C->hidden projection Dense), then 4 text-embedding layers, then
    // the multimodal transformer + head. TextEmbeddingLayerCount mirrors LayoutLMv2's split.
    // Three, not four: the token EmbeddingLayer and the sinusoidal PositionalEncodingLayer that
    // used to open this section are now a single LayoutEmbeddingLayer, which also carries the 2D
    // layout terms. The LayerNorm and Dropout after them are unchanged.
    private const int TextEmbeddingLayerCount = 3;

    /// <summary>
    /// Full text+image fusion entry (industry-standard LayoutXLM): encodes BOTH a token-ID sequence and
    /// a document image through the two visual/text streams and fuses them via the transformer. Reference
    /// LayoutXLM requires both; the single-input Predict path additionally supports each modality alone.
    /// </summary>
    public Tensor<T> EncodeMultimodal(Tensor<T> textTokens, Tensor<T> documentImage)
    {
        // Inference entry: mirror Predict()/PredictCore by suppressing gradient-tape recording
        // (PyTorch torch.no_grad() semantics). RunMultimodal issues raw Engine.Reshape/Permute/
        // Concatenate ops that would otherwise record onto the shared autodiff tape; if a prior
        // training pass left that singleton tape non-empty, replaying it here poisons the fusion
        // forward with stale/NaN buffers. NoGradScope makes this direct call as tape-clean as
        // the Predict()-wrapped image-only path. ForwardForTraining keeps recording (no scope).
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return RunMultimodal(textTokens, PreprocessDocument(documentImage));
    }

    // Runs LayoutXLM's real two-stream forward: independent visual and text streams (whichever are
    // present) concatenated on the sequence axis (text first), then the shared multimodal transformer + head with
    // the spatial-aware attention bias. Text-only input skips the visual backbone; an image is encoded as visual
    // tokens rather than chained from the conv backbone into the text embedding.
    private Tensor<T> RunMultimodal(Tensor<T>? textTokens, Tensor<T>? documentImage,
        Action<ILayer<T>, Tensor<T>>? onLayerOutput = null)
    {
        Tensor<T>? textSeq = textTokens is not null ? RunTextStream(textTokens, onLayerOutput) : null;
        Tensor<T>? visualSeq = documentImage is not null ? RunVisualStream(documentImage, onLayerOutput) : null;

        Tensor<T> seq;
        if (textSeq is not null && visualSeq is not null)
        {
            // Fuse the two streams the way LayoutXLM (LayoutLMv2's architecture; transformers LayoutLMv2Model) does:
            // stack the text token sequence and then the visual token sequence along the SEQUENCE axis into one joint
            // sequence, then run the shared multimodal transformer over it. Both streams must first
            // agree on layout — the visual backbone emits a batched [B, Lvis, D] but the text stream
            // can emit an unbatched [Ltext, D] (and a continuous-valued token tensor projects to
            // [1, D]); normalize both to [B, L, D] so the concatenation matches on batch and hidden
            // and only grows the sequence axis. Concatenating on axis 0 with mismatched ranks (the
            // previous behavior) was invalid and only appeared to work when the output buffer's
            // unwritten tail happened to be zero.
            var vis = AlignToBatchedSequence(visualSeq);
            var txt = AlignToBatchedSequence(textSeq);
            seq = Engine.TensorConcatenate([txt, vis], axis: 1);
        }
        else
            seq = textSeq ?? visualSeq
                ?? throw new ArgumentException("LayoutXLM requires text token IDs (rank <= 2) or a document image (rank >= 3).");

        // Spatial-aware self-attention as LayoutLMv2: one bias over the joint sequence (text first), shared by every
        // encoder layer, and XLM-RoBERTa's pad tokens (id 1) kept out of every token's attention.
        var (tables, rest) = SplitSpatialBiasTables();
        Tensor<T>? bias = null, keyMask = null;
        if (tables.Length == 3)
        {
            int textLength = textSeq is null ? 0 : textSeq.Shape[textSeq.Rank - 2];
            int visualLength = visualSeq is null ? 0 : visualSeq.Shape[visualSeq.Rank - 2];
            (bias, keyMask) = LayoutSpatialAttentionBias.ForJointSequence(Engine, tables, textTokens,
                seq.Rank == 3 ? seq.Shape[0] : 1, textLength, visualLength, _visualGridH, _visualGridW, padTokenId: 1, scale: 1.0);
        }

        return LayoutSpatialAttentionBias.RunLayers(rest, seq, bias, keyMask, onLayerOutput);
    }

    // The layers after the text embedding: the spatial bias tables (the EmbeddingLayers that open this section in
    // CreateDefaultLayoutXLMLayers; none in a custom stack without them) and the transformer + head.
    private (EmbeddingLayer<T>[] Tables, List<ILayer<T>> Remaining) SplitSpatialBiasTables()
    {
        var tables = new List<EmbeddingLayer<T>>();
        var rest = new List<ILayer<T>>();
        for (int i = VisualBackbonePrefixLength + TextEmbeddingLayerCount; i < Layers.Count; i++)
        {
            if (rest.Count == 0 && tables.Count < 3 && Layers[i] is EmbeddingLayer<T> table)
                tables.Add(table);
            else
                rest.Add(Layers[i]);
        }

        return (tables.ToArray(), rest);
    }

    // Normalizes a token sequence to a batched [B, L, D] layout so the two fusion streams concatenate
    // cleanly on the sequence axis. A [L, D] stream (unbatched, e.g. the text embedding on a rank-1
    // token vector) gains a leading batch of 1; a continuous [1, D] projection becomes a single-token
    // [1, 1, D]; an already-batched [B, L, D] passes through unchanged.
    private Tensor<T> AlignToBatchedSequence(Tensor<T> t)
    {
        if (t.Rank == 3) return t;
        if (t.Rank == 2) return Engine.Reshape(t, new[] { 1, t.Shape[0], t.Shape[1] });
        throw new ArgumentException($"Fusion stream must be rank 2 or 3, got rank {t.Rank}.");
    }

    private Tensor<T> RunTextStream(Tensor<T> textTokens, Action<ILayer<T>, Tensor<T>>? onLayerOutput = null)
    {
        var x = textTokens;
        for (int i = VisualBackbonePrefixLength; i < VisualBackbonePrefixLength + TextEmbeddingLayerCount && i < Layers.Count; i++)
        {
            x = Layers[i].Forward(x);
            onLayerOutput?.Invoke(Layers[i], x);
        }
        return x;
    }

    private Tensor<T> RunVisualStream(Tensor<T> documentImage, Action<ILayer<T>, Tensor<T>>? onLayerOutput = null)
    {
        var x = documentImage;
        int projIndex = VisualBackbonePrefixLength - 1;
        for (int i = 0; i < projIndex; i++)
        {
            x = Layers[i].Forward(x);
            onLayerOutput?.Invoke(Layers[i], x);
        }
        if (x.Rank >= 3)
        {
            _visualGridH = x.Shape[x.Rank - 2];
            _visualGridW = x.Shape[x.Rank - 1];
        }

        x = FlattenSpatialToTokens(x);
        if (projIndex >= 0 && projIndex < Layers.Count)
        {
            x = Layers[projIndex].Forward(x);
            onLayerOutput?.Invoke(Layers[projIndex], x);
        }
        return x;
    }

    // [C, H, W] -> [H*W, C]; [B, C, H, W] -> [B, H*W, C].
    private Tensor<T> FlattenSpatialToTokens(Tensor<T> feat)
    {
        if (feat.Rank == 4)
        {
            int b = feat.Shape[0], c = feat.Shape[1], n = feat.Shape[2] * feat.Shape[3];
            return Engine.TensorPermute(Engine.Reshape(feat, new[] { b, c, n }), new[] { 0, 2, 1 });
        }
        if (feat.Rank == 3)
        {
            int c = feat.Shape[0], n = feat.Shape[1] * feat.Shape[2];
            return Engine.TensorPermute(Engine.Reshape(feat, new[] { c, n }), new[] { 1, 0 });
        }
        return feat;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Training-mode counterpart of <see cref="Predict"/>'s modality routing. Without
    /// this override, <see cref="NeuralNetworkBase{T}.ForwardForTraining"/> walks
    /// <c>Layers</c> from index 0, sending text-only inputs into the rank-4-only Conv
    /// visual backbone and throwing immediately. Routing here keeps the dual-stream
    /// semantics consistent across Predict and Train so a model trained on text-only
    /// data (paper §4.2 fine-tunes) sees the same code path on inference.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        if (_useNativeMode && IsTokenSequenceInput(input))
        {
            return RunMultimodal(AsTokenGrid(input), null);
        }
        // Image-only training input: run the real visual stream, not the base linear chain.
        return _useNativeMode ? RunMultimodal(null, input) : base.ForwardForTraining(input);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Diagnostic counterpart of <see cref="Predict"/>'s modality routing for the
    /// inspector path that the base implementation walks <c>Layers</c> from index 0 on
    /// (used by the model-family scaffold's <c>NamedLayerActivations_ShouldBeNonEmpty</c>
    /// probe and the public introspection surface). Text-only callers skip the visual
    /// backbone prefix — paper §3.4 says the visual stream is omitted under MVLM-style
    /// text-only operation — so the dictionary still reports a sensible non-empty set of
    /// activations for the layers that actually fired, rather than throwing at the Conv7×7
    /// when no image was supplied.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        if (!_useNativeMode)
            return base.GetNamedLayerActivations(input);

        // The same RunMultimodal as the training forward, so the transformer runs with the spatial bias and the
        // padding mask; the bias tables are read by the attention, not run on the sequence, and record nothing.
        var activations = new Dictionary<string, Tensor<T>>();
        void Record(ILayer<T> layer, Tensor<T> layerOutput) =>
            activations[$"Layer_{Layers.IndexOf(layer)}_{layer.GetType().Name}"] = layerOutput.Clone();
        if (IsTokenSequenceInput(input))
            RunMultimodal(AsTokenGrid(input), null, Record);
        else
            RunMultimodal(null, input, Record);
        return activations;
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
