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
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.Document.GraphBased;

/// <summary>
/// TRIE (Text Reading and Information Extraction) for end-to-end document understanding.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TRIE combines text reading (OCR) with information extraction in an end-to-end framework,
/// using graph neural networks to model relationships between text entities and extract
/// structured information.
/// </para>
/// <para>
/// <b>For Beginners:</b> TRIE does reading and extraction together:
/// 1. Reads text from document images
/// 2. Builds a graph of text entities
/// 3. Extracts key-value pairs and entities
/// 4. Outputs structured information
///
/// Key features:
/// - End-to-end text reading + extraction
/// - Graph-based entity relationship modeling
/// - Joint optimization of OCR and IE
/// - Strong performance on receipts and forms
///
/// The default native head scores entity types only. Form extraction requires a custom
/// or ONNX head that also outputs confidence, key and value character logits and a box per row.
/// <code>
/// var model = new TRIE&lt;float&gt;(architectureWithReadingHead);
/// var result = model.ExtractFormFields(documentImage);
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "TRIE: End-to-End Text Reading and Information Extraction" (ACM MM 2020)
/// https://arxiv.org/abs/2005.13118
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GraphNetwork)]
[ModelTask(ModelTask.Detection)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TRIE: End-to-End Text Reading and Information Extraction for Document Understanding", "https://doi.org/10.48550/arXiv.2005.13118", Year = 2020, Authors = "Peng Zhang, Yunlu Xu, Zhanzhan Cheng, Shiliang Pu, Jing Lu, Liang Qiao, Yi Niu, Fei Wu")]
[PaperOptimizer(OptimizerKind.Adadelta, LearningRate = 1.0, DecayRate = 0.1,
                StepSize = 40, Schedule = LearningRateSchedulerType.Step,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Source = "Zhang et al. 2020, Sec. 4.1: the ADADELTA optimization method with the "
                        + "learning rate set to 1.0 at the beginning and decreased to a tenth every 40 "
                        + "epochs.")]
public partial class TRIE<T> : DocumentNeuralNetworkBase<T>, IFormUnderstanding<T>, ITextDetector<T>
{
    private readonly TRIEOptions _options;

    #region Fields

    private readonly bool _useNativeMode;
    private readonly InferenceSession? _onnxSession;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly int _visualDim;
    private readonly int _textDim;
    private readonly int _graphDim;
    private readonly int _numEntityTypes;
    private readonly int _maxEntities;

    // Native mode layers
    private readonly List<ILayer<T>> _visualEncoderLayers = [];
    private readonly List<ILayer<T>> _textEncoderLayers = [];
    private readonly List<ILayer<T>> _graphLayers = [];
    private readonly List<ILayer<T>> _extractionLayers = [];

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override DocumentType SupportedDocumentTypes => DocumentType.Form;

    /// <inheritdoc/>
    public override bool RequiresOCR => false;

    /// <inheritdoc/>
    public int ExpectedImageSize => ImageSize;

    /// <summary>
    /// Gets the number of entity types.
    /// </summary>
    public int NumEntityTypes => _numEntityTypes;

    /// <inheritdoc/>
    public bool SupportsRotatedText => true;

    /// <inheritdoc/>
    public int MinTextHeight => 8;

    /// <inheritdoc/>
    public bool SupportsPolygonOutput => true;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a TRIE model with default configuration for native training.
    /// </summary>
    public TRIE()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 512, inputWidth: 512,
            outputSize: 256))
    {
    }

    /// <summary>
    /// Creates a TRIE model using a pre-trained ONNX model for inference.
    /// </summary>
    public TRIE(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TRIEOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new TRIEOptions();
        Options = _options;

        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentNullException(nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}", onnxModelPath);

        _useNativeMode = false;
        // Validated after the path checks so a missing model file reports itself
        // as FileNotFoundException rather than being pre-empted by the options.
        _options.Validate();

        _visualDim = _options.VisualDim;
        _textDim = _options.TextDim;
        _graphDim = _options.GraphDim;
        _numEntityTypes = _options.NumEntityTypes;
        _maxEntities = _options.MaxEntities;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        ImageSize = _options.ImageSize;

        _onnxSession = new InferenceSession(onnxModelPath);

        InitializeLayers();
    }

    /// <summary>
    /// Creates a TRIE model using native layers for training and inference.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Default Configuration (TRIE from ACM MM 2020):</b>
    /// - Visual encoder: ResNet backbone
    /// - Text encoder: BiLSTM
    /// - Graph reasoning module
    /// - Multi-task extraction heads
    /// </para>
    /// </remarks>
    public TRIE(
        NeuralNetworkArchitecture<T> architecture,
        TRIEOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new TRIEOptions();
        _options.Validate();
        Options = _options;

        _useNativeMode = true;
        _visualDim = _options.VisualDim;
        _textDim = _options.TextDim;
        _graphDim = _options.GraphDim;
        _numEntityTypes = _options.NumEntityTypes;
        _maxEntities = _options.MaxEntities;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        ImageSize = _options.ImageSize;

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

        Layers.AddRange(LayerHelper<T>.CreateDefaultTRIELayers(
            imageSize: ImageSize,
            visualDim: _visualDim,
            textDim: _textDim,
            graphDim: _graphDim,
            numEntityTypes: _numEntityTypes,
            maxEntities: _maxEntities));
    }

    #endregion

    #region IFormUnderstanding Implementation

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">The output lacks the text recognition and box columns required to read form fields.</exception>
    public FormFieldResult<T> ExtractFormFields(Tensor<T> documentImage)
    {
        return ExtractFormFields(documentImage, 0.5);
    }

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">The output lacks the text recognition and box columns required to read form fields.</exception>
    public FormFieldResult<T> ExtractFormFields(Tensor<T> documentImage, double confidenceThreshold)
    {
        var startTime = DateTime.UtcNow;
        var fields = ParseFormFields(EncodeDocument(documentImage), confidenceThreshold);

        return new FormFieldResult<T>
        {
            Fields = fields,
            ProcessingTimeMs = (DateTime.UtcNow - startTime).TotalMilliseconds
        };
    }

    /// <inheritdoc/>
    public Dictionary<string, string> ExtractKeyValuePairs(Tensor<T> documentImage)
    {
        var result = ExtractFormFields(documentImage);
        return result.Fields.ToDictionary(f => f.FieldName, f => f.FieldValue);
    }

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">Always: TRIE (Zhang et al. 2020) has no checkbox head.</exception>
    public IEnumerable<CheckboxResult<T>> DetectCheckboxes(Tensor<T> documentImage)
    {
        throw new NotSupportedException("TRIE has no checkbox head, so it cannot tell whether a page has checkboxes.");
    }

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">Always: TRIE (Zhang et al. 2020) has no signature head.</exception>
    public IEnumerable<SignatureResult<T>> DetectSignatures(Tensor<T> documentImage)
    {
        throw new NotSupportedException("TRIE has no signature head, so it cannot tell whether a page has signatures.");
    }

    /// <summary>
    /// The width of one row of TRIE's end-to-end output (Zhang et al. 2020): the detection confidence, the
    /// entity-type scores, the key and value text-reading logits and the normalized <c>[x1, y1, x2, y2]</c> box.
    /// </summary>
    private int ReadingRowWidth => 1 + _numEntityTypes + ((KeySteps + ValueSteps) * CharacterVocabulary) + 4;

    /// <summary>The output viewed as <c>[rows, ReadingRowWidth]</c>, the layout the field and text-region readers decode.</summary>
    /// <exception cref="NotSupportedException">
    /// The rows have another width. The native head (<c>CreateDefaultTRIELayers</c>) ends in the entity-type scores
    /// alone, so its rows hold no text reading and no box to decode.
    /// </exception>
    private Tensor<T> ReadingRows(Tensor<T> output)
    {
        int width = output.Length / output.Shape[0];
        if (width != ReadingRowWidth)
            throw new NotSupportedException(
                $"TRIE reads fields and text regions from rows of {ReadingRowWidth} values (a confidence, {_numEntityTypes} entity-type scores, " +
                $"{KeySteps} + {ValueSteps} steps of {CharacterVocabulary} character logits and a box), but this output's rows hold {width}. " +
                "The native head scores entity types only; load a model whose output carries the text reading and the boxes.");
        return Engine.Reshape(output, new[] { output.Shape[0], width });
    }

    internal IList<FormField<T>> ParseFormFields(Tensor<T> output, double threshold)
    {
        if (output.Rank == 0 || output.Length == 0)
            return new List<FormField<T>>();
        var matrix = ReadingRows(output);
        int numEntities = Math.Min(matrix.Shape[0], _maxEntities);
        var (rows, scores) = DocumentTensorOps.RowsAtLeast(Engine, matrix, numEntities, 0, NumOps.FromDouble(threshold));
        if (rows.Length == 0)
            return new List<FormField<T>>();
        double[] scoreValues = new Tensor<T>(scores, new[] { scores.Length }).Cast<double>().ToArray();

        // Entity type: the first best of the type scores in columns 1 .. numEntityTypes.
        int[] types = _numEntityTypes <= 0
            ? new int[numEntities]
            : DocumentTensorOps.RowArgMax(Engine, Engine.TensorSlice(matrix, new[] { 0, 1 }, new[] { numEntities, _numEntityTypes }));
        var (boxes, _) = DocumentTensorOps.PageBoxes(Engine,
            Engine.TensorSlice(matrix, new[] { 0, ReadingRowWidth - 4 }, new[] { numEntities, 4 }), ImageSize);

        return rows.Select((i, k) =>
        {
            int entityType = types[i];

            // Field name and value from the key and value text-reading logits.
            int keyStart = _numEntityTypes + 1;
            string fieldName = DecodeFieldText(matrix, i, keyStart, KeySteps);
            string fieldValue = DecodeFieldText(matrix, i, keyStart + (KeySteps * CharacterVocabulary), ValueSteps);

            // Map entity type to field type
            string fieldType = entityType switch
            {
                0 => "text",
                1 => "name",
                2 => "date",
                3 => "number",
                4 => "address",
                5 => "email",
                6 => "phone",
                7 => "checkbox",
                8 => "signature",
                _ => "other"
            };

            return new FormField<T>
            {
                FieldName = string.IsNullOrEmpty(fieldName) ? $"field_{entityType}_{i}" : fieldName,
                FieldValue = fieldValue,
                FieldType = fieldType,
                Confidence = scores[k],
                ConfidenceValue = scoreValues[k],
                BoundingBox = new Vector<T>(boxes.Skip(4 * i).Take(4).ToArray())
            };
        }).ToList<FormField<T>>();
    }

    /// <summary>Character classes of the text-reading head: PAD, BOS, EOS and the 212 characters of <see cref="DecodeTokensToText"/>.</summary>
    private const int CharacterVocabulary = 215;
    private const int BosToken = 1, EosToken = 2;
    private const int KeySteps = 32, ValueSteps = 64;

    /// <summary>
    /// TRIE's text reading (Zhang et al. 2020, Sec. 3.2): the attention decoder emits, per step, logits over the
    /// character vocabulary; each step's character is the argmax, PAD and BOS are skipped and EOS ends the text.
    /// The <paramref name="steps"/> steps of <see cref="CharacterVocabulary"/> logits start at column
    /// <paramref name="start"/> of row <paramref name="row"/>; steps beyond the row's width are absent.
    /// </summary>
    private string DecodeFieldText(Tensor<T> matrix, int row, int start, int steps)
    {
        int available = Math.Min(steps, Math.Max(0, (matrix.Shape[1] - start) / CharacterVocabulary));
        if (available == 0)
            return string.Empty;
        var logits = Engine.Reshape(
            Engine.TensorSlice(matrix, new[] { row, start }, new[] { 1, available * CharacterVocabulary }),
            new[] { available, CharacterVocabulary });
        return DecodeTokensToText(DocumentTensorOps.RowArgMax(Engine, logits)
            .TakeWhile(t => t != EosToken).Where(t => t > BosToken).ToList());
    }

    /// <summary>
    /// Decodes token IDs to text.
    /// </summary>
    private static string DecodeTokensToText(List<int> tokens)
    {
        if (tokens.Count == 0) return string.Empty;

        var sb = new System.Text.StringBuilder();
        foreach (int token in tokens)
        {
            char c = token switch
            {
                >= 3 and <= 34 => (char)(token - 3 + 32),    // Space, punctuation, digits
                >= 35 and <= 60 => (char)(token - 35 + 65),  // A-Z
                >= 61 and <= 86 => (char)(token - 61 + 97),  // a-z
                >= 87 and <= 214 => (char)(token - 87 + 128), // Extended ASCII
                _ => '?' // Unknown
            };
            sb.Append(c);
        }

        return sb.ToString();
    }

    #endregion

    #region ITextDetector Implementation

    /// <inheritdoc/>
    public TextDetectionResult<T> DetectText(Tensor<T> documentImage)
    {
        return DetectText(documentImage, 0.5);
    }

    /// <inheritdoc/>
    public TextDetectionResult<T> DetectText(Tensor<T> documentImage, double confidenceThreshold)
    {
        ValidateImageShape(documentImage);
        var startTime = DateTime.UtcNow;

        var preprocessed = PreprocessDocument(documentImage);
        var output = _useNativeMode ? Forward(preprocessed) : RunOnnxInference(preprocessed);

        var regions = ParseTextRegions(output, confidenceThreshold);

        return new TextDetectionResult<T>
        {
            TextRegions = regions,
            ProcessingTimeMs = (DateTime.UtcNow - startTime).TotalMilliseconds
        };
    }

    /// <inheritdoc/>
    public IEnumerable<TextDetectionResult<T>> DetectTextBatch(IEnumerable<Tensor<T>> documentImages)
    {
        foreach (var image in documentImages)
            yield return DetectText(image);
    }

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">Always: this network scores no pixels.</exception>
    public Tensor<T> GetHeatmap()
    {
        throw new NotSupportedException("TRIE has no text map: this network does not score pixels.");
    }

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">Always: this network scores no pixels.</exception>
    public Tensor<T> GetProbabilityMap(Tensor<T> image)
    {
        throw new NotSupportedException("TRIE has no text map: this network does not score pixels.");
    }

    /// <summary>
    /// The detections of rows in <see cref="ReadingRows"/>'s layout whose confidence reaches
    /// <paramref name="threshold"/>, each located by its row's box scaled to the page and clamped to it (a box with no
    /// area is no detection), its polygon the box's four corners clockwise from the top left.
    /// </summary>
    internal List<TextRegion<T>> ParseTextRegions(Tensor<T> output, double threshold)
    {
        if (output.Rank == 0 || output.Length == 0)
            return new List<TextRegion<T>>();
        var matrix = ReadingRows(output);
        int numDetections = Math.Min(matrix.Shape[0], _maxEntities);
        var (rows, scores) = DocumentTensorOps.RowsAtLeast(Engine, matrix, numDetections, 0, NumOps.FromDouble(threshold));
        if (rows.Length == 0)
            return new List<TextRegion<T>>();
        var (boxes, hasArea) = DocumentTensorOps.PageBoxes(Engine,
            Engine.TensorSlice(matrix, new[] { 0, ReadingRowWidth - 4 }, new[] { numDetections, 4 }), ImageSize);
        return rows.Select((i, k) => (i, k)).Where(p => hasArea[p.i]).Select(p =>
        {
            T[] b = boxes.Skip(4 * p.i).Take(4).ToArray();
            return new TextRegion<T>
            {
                Confidence = scores[p.k],
                BoundingBox = new Vector<T>(b),
                PolygonPoints = new[]
                {
                    new Vector<T>(new[] { b[0], b[1] }), new Vector<T>(new[] { b[2], b[1] }),
                    new Vector<T>(new[] { b[2], b[3] }), new Vector<T>(new[] { b[0], b[3] })
                },
                Index = p.i
            };
        }).ToList();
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
        sb.AppendLine("TRIE Model Summary");
        sb.AppendLine("==================");
        sb.AppendLine($"Mode: {(_useNativeMode ? "Native (Trainable)" : "ONNX (Inference)")}");
        sb.AppendLine($"Architecture: Visual + Text + Graph Encoder");
        sb.AppendLine($"Visual Dimension: {_visualDim}");
        sb.AppendLine($"Text Dimension: {_textDim}");
        sb.AppendLine($"Graph Dimension: {_graphDim}");
        sb.AppendLine($"Entity Types: {_numEntityTypes}");
        sb.AppendLine($"Max Entities: {_maxEntities}");
        sb.AppendLine($"Image Size: {ImageSize}x{ImageSize}");
        sb.AppendLine($"End-to-End: Yes");
        sb.AppendLine($"Total Layers: {Layers.Count}");
        return sb.ToString();
    }

    #endregion

    #region Preprocessing

    /// <summary>
    /// Applies TRIE's industry-standard preprocessing: ImageNet normalization.
    /// </summary>
    /// <remarks>
    /// TRIE (Text Reading in-the-wild for Extraction) uses ImageNet normalization with
    /// mean=[0.485, 0.456, 0.406] and std=[0.229, 0.224, 0.225].
    /// </remarks>
    protected override Tensor<T> ApplyDefaultPreprocessing(Tensor<T> rawImage)
        => DocumentTensorOps.NormalizeChannels(Engine, EnsureBatchDimension(rawImage),
            DocumentTensorOps.ImageNetMean, DocumentTensorOps.ImageNetStd);

    /// <summary>
    /// Applies TRIE's industry-standard postprocessing: pass-through (entity extraction outputs are already final).
    /// </summary>
    protected override Tensor<T> ApplyDefaultPostprocessing(Tensor<T> modelOutput) => modelOutput;

    #endregion

    #region Serialization

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "TRIE",
            Description = "TRIE for end-to-end text reading and information extraction (ACM MM 2020)",
            FeatureCount = _graphDim,
            Complexity = Layers.Count,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "visual_dim", _visualDim },
                { "text_dim", _textDim },
                { "graph_dim", _graphDim },
                { "num_entity_types", _numEntityTypes },
                { "max_entities", _maxEntities },
                { "image_size", ImageSize },
                { "use_native_mode", _useNativeMode }
            },
            ModelDataProvider = () => SafeSerialize()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    #endregion

    #region NeuralNetworkBase Implementation

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        var preprocessed = PreprocessDocument(input);
        return _useNativeMode ? Forward(preprocessed) : RunOnnxInference(preprocessed);
    }

    // Layer roles in CreateDefaultTRIELayers order: [0..VisualEncoderLayerCount) = visual backbone
    // (conv/BN/pool + a channel conv), then the text encoder, then the shared graph-reasoning and
    // extraction heads. TRIE (Zhang et al. 2020) reads BOTH a document image and its text tokens;
    // this native forward is modality-robust — it routes by input rank so a token-only input goes to
    // the text encoder and an image goes through the visual backbone, both feeding the shared graph +
    // extraction stack. Without this the base linear walk sends the rank-1 token vector into the
    // rank-4-only Conv backbone and throws ("expected input depth 1, got 16").
    private const int VisualEncoderLayerCount = 4;
    private const int TextEncoderLayerCount = 2;

    // Visual stream: conv backbone -> flatten spatial grid to a [Nv, F] token/node matrix.
    private Tensor<T> RunVisualStream(Tensor<T> image)
    {
        var feats = image;
        for (int i = 0; i < VisualEncoderLayerCount && i < Layers.Count; i++)
            feats = Layers[i].Forward(feats);
        return FlattenSpatialToTokens(feats);
    }

    // Text stream: the token encoder (skips the visual conv backbone). Returns [F] or [Nt, F].
    private Tensor<T> RunTextStream(Tensor<T> tokens)
    {
        var feats = tokens;
        for (int i = VisualEncoderLayerCount; i < VisualEncoderLayerCount + TextEncoderLayerCount && i < Layers.Count; i++)
            feats = Layers[i].Forward(feats);
        return feats;
    }

    // Shared graph-reasoning + extraction heads over [N, F] node features. The graph-convolution layers
    // need rank-2 [N, F] (a rank-1 [F] text vector is a single node) — normalize, then squeeze back so a
    // token-only forward keeps its original output rank.
    private Tensor<T> RunSharedGraph(Tensor<T> feats)
    {
        bool squeezeBack = feats.Rank == 1;
        if (squeezeBack) feats = Engine.Reshape(feats, new[] { 1, feats.Shape[0] });

        for (int i = VisualEncoderLayerCount + TextEncoderLayerCount; i < Layers.Count; i++)
            feats = Layers[i].Forward(feats);

        if (squeezeBack && feats.Rank == 2 && feats.Shape[0] == 1)
            feats = Engine.Reshape(feats, new[] { feats.Shape[1] });
        return feats;
    }

    // Single-modality forward: route a token-only (rank <= 2) input through the text stream and a
    // document image (rank >= 3) through the visual backbone, both feeding the shared graph stack.
    // This is the graceful degradation path — a caller with only ONE modality still gets a valid output
    // (TRIE/PICK/DocGCN reference impls typically require both), which is where we exceed them.
    private Tensor<T> RunModalityForward(Tensor<T> input)
        => RunSharedGraph(input.Rank <= 2 ? RunTextStream(input) : RunVisualStream(input));

    // Modality-robust fused forward (Zhang et al. 2020, §3: TRIE reasons jointly over multimodal nodes).
    // Mirrors the LayoutXLM/LayoutLMv2 RunMultimodal pattern: run each PRESENT stream, and when BOTH are
    // available stack the visual token-nodes and text token-nodes into one joint node set along the NODE
    // axis (axis 0 for the graph models' [N, F] layout, vs LayoutXLM's [B, L, D] axis-1) so the shared
    // GraphConvolutionalLayer stack reasons over text + visual nodes together. Missing either modality
    // gracefully falls back to the single-stream path.
    private Tensor<T> RunFusedModalityForward(Tensor<T>? tokens, Tensor<T>? image)
    {
        var textSeq = tokens is not null ? RunTextStream(tokens) : null;
        var visualSeq = image is not null ? RunVisualStream(image) : null;

        Tensor<T> feats;
        if (textSeq is not null && visualSeq is not null)
        {
            // Align both streams to a rank-2 [N, F] node matrix (the visual backbone may emit a batched
            // [B, Nv, F] and the text stream an unbatched [F] / [Nt, F]) so the node-axis concat lines up.
            var vis = AlignToNodeMatrix(visualSeq);
            var txt = AlignToNodeMatrix(textSeq);
            feats = Engine.TensorConcatenate(new[] { vis, txt }, axis: 0);   // [Nv + Nt, F]
        }
        else
        {
            feats = textSeq ?? visualSeq
                ?? throw new ArgumentException("TRIE requires text token IDs (rank <= 2) or a document image (rank >= 3).");
        }
        return RunSharedGraph(feats);
    }

    // Normalizes a stream output to a rank-2 [N, F] node matrix for node-axis fusion.
    private Tensor<T> AlignToNodeMatrix(Tensor<T> s)
    {
        if (s.Rank == 1) return Engine.Reshape(s, new[] { 1, s.Shape[0] });                       // [F] -> [1, F]
        // A joint attention sequence represents one document. Flattening the batch dimension
        // here would let every text token attend to every other document's image.
        if (s.Rank == 3)
        {
            if (s.Shape[0] != 1)
                throw new ArgumentException("Fused TRIE inference requires a single document per text sequence.");
            return Engine.Reshape(s, new[] { s.Shape[1], s.Shape[2] });
        }
        return s;                                                                                  // already [N, F]
    }

    /// <summary>
    /// Modality-robust fused inference: reasons jointly over BOTH a document image and its text tokens
    /// by concatenating their encoded node sets and running the shared graph stack. Pass <c>null</c> for
    /// a missing modality and the model gracefully degrades to the remaining stream — reference TRIE
    /// implementations require both modalities, so single-modality support is where this exceeds them.
    /// </summary>
    /// <param name="textTokens">Token features/IDs (rank &lt;= 2), or null when only an image is available.</param>
    /// <param name="documentImage">Raw image, or null for text alone. When text is supplied, pass
    /// one image as [channels, height, width] or [1, channels, height, width].</param>
    public Tensor<T> PredictMultimodal(Tensor<T>? textTokens, Tensor<T>? documentImage)
    {
        if (!_useNativeMode)
            throw new NotSupportedException("Multimodal fusion is only available in native mode.");
        if (textTokens is null && documentImage is null)
            throw new ArgumentException("PredictMultimodal requires at least one of textTokens or documentImage.");

        SetTrainingMode(false);
        var image = documentImage is not null ? PreprocessDocument(documentImage) : null;
        return RunFusedModalityForward(textTokens, image);
    }

    // [C, H, W] -> [H*W, C]; [B, C, H, W] -> [B, H*W, C]. Puts channels last so each spatial location
    // becomes a token whose feature vector the downstream Dense layers map over.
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
    protected override Tensor<T> Forward(Tensor<T> input)
        => _useNativeMode ? RunModalityForward(input) : base.Forward(input);

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
        => _useNativeMode ? RunModalityForward(input) : base.ForwardForTraining(input);

    /// <inheritdoc/>
    /// <remarks>
    /// Diagnostic counterpart of the modality routing in <see cref="RunModalityForward"/>: the base
    /// implementation walks <c>Layers</c> from index 0, sending a token-only input into the rank-4-only
    /// Conv backbone and throwing before it records anything. Record only the layers that actually fire
    /// for the supplied modality so the activations dictionary is non-empty and meaningful.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        if (!_useNativeMode)
            return base.GetNamedLayerActivations(input);

        var activations = new Dictionary<string, Tensor<T>>();
        var current = input;
        if (input.Rank <= 2)
        {
            for (int i = VisualEncoderLayerCount; i < VisualEncoderLayerCount + TextEncoderLayerCount && i < Layers.Count; i++)
            {
                current = Layers[i].Forward(current);
                activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
            }
        }
        else
        {
            for (int i = 0; i < VisualEncoderLayerCount && i < Layers.Count; i++)
            {
                current = Layers[i].Forward(current);
                activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
            }
            current = FlattenSpatialToTokens(current);
        }
        if (current.Rank == 1)
            current = Engine.Reshape(current, new[] { 1, current.Shape[0] });
        for (int i = VisualEncoderLayerCount + TextEncoderLayerCount; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
            activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
        }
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
