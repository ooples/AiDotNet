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

namespace AiDotNet.Document.PixelToSequence;

/// <summary>
/// MATCHA (Math-Aware Transformer for Chart Harvesting and Analysis) for chart understanding.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// MATCHA is designed specifically for understanding charts and plots, combining
/// math-aware pre-training with visual encoding to extract data, answer questions,
/// and summarize chart content.
/// </para>
/// <para>
/// <b>For Beginners:</b> MATCHA specializes in understanding charts:
/// 1. Reads bar charts, line graphs, pie charts, scatter plots
/// 2. Extracts underlying numerical data
/// 3. Answers questions about chart content
/// 4. Generates summaries of chart insights
///
/// Key features:
/// - Math-aware pre-training for numerical reasoning
/// - Pix2Struct-based architecture
/// - Chart derendering (image to data table)
/// - Chart QA and summarization
///
/// Example usage:
/// <code>
/// var model = new MATCHA&lt;float&gt;(architecture);
/// var result = model.AnswerQuestion(chartImage, "What is the highest value?");
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "MatCha: Enhancing Visual Language Pretraining with Math Reasoning and Chart Derendering" (ACL 2023)
/// https://arxiv.org/abs/2212.09662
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
[ResearchPaper("MatCha: Enhancing Visual Language Pretraining with Math Reasoning and Chart Derendering", "https://doi.org/10.48550/arXiv.2212.09662", Year = 2023, Authors = "Fangyu Liu, Francesco Piccinno, Syrine Krichene, Chenxi Pang, Kenton Lee, Mandar Joshi, Yasemin Altun, Nigel Collier, Julian Martin Eisenschlos")]
public partial class MATCHA<T> : DocumentNeuralNetworkBase<T>, IDocumentQA<T>, ITableExtractor<T>
{
    private readonly MATCHAOptions _options;

    #region Fields

    private readonly bool _useNativeMode;
    private readonly InferenceSession? _onnxSession;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly int _encoderDim;
    private readonly int _decoderDim;
    private readonly int _encoderLayers;
    private readonly int _decoderLayers;
    private readonly int _numHeads;
    private readonly int _vocabSize;
    private readonly int _maxPatchesPerImage;

    // Native mode layers
    private bool _nativeLayersInitialized;

    // Learnable embeddings

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override DocumentType SupportedDocumentTypes => DocumentType.All;

    /// <inheritdoc/>
    public override bool RequiresOCR => false;

    /// <inheritdoc/>
    public int ExpectedImageSize => ImageSize;

    /// <summary>
    /// Gets the maximum patches per image.
    /// </summary>
    public int MaxPatchesPerImage => _maxPatchesPerImage;

    /// <summary>
    /// Gets the supported chart types.
    /// </summary>
    public IReadOnlyList<string> SupportedChartTypes { get; } =
    [
        "bar_chart", "line_chart", "pie_chart", "scatter_plot",
        "area_chart", "histogram", "box_plot", "heatmap"
    ];

    /// <inheritdoc/>
    public bool SupportsBorderedTables => true;

    /// <inheritdoc/>
    public bool SupportsBorderlessTables => true;

    /// <inheritdoc/>
    public bool SupportsMergedCells => false;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a MATCHA model using a pre-trained ONNX model for inference.
    /// </summary>
    public MATCHA(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        MATCHAOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new MATCHAOptions();
        Options = _options;

        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentNullException(nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}", onnxModelPath);

        _useNativeMode = false;
        // Validated after the path checks so a missing model file reports itself
        // as FileNotFoundException rather than being pre-empted by the options.
        _options.Validate();

        _encoderDim = _options.EncoderDim;
        _decoderDim = _options.DecoderDim;
        _encoderLayers = _options.EncoderLayers;
        _decoderLayers = _options.DecoderLayers;
        _numHeads = _options.NumHeads;
        _vocabSize = _options.VocabSize;
        _maxPatchesPerImage = _options.MaxPatchesPerImage;
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        ImageSize = _options.ImageSize;
        MaxSequenceLength = _options.MaxSequenceLength;

        _onnxSession = new InferenceSession(onnxModelPath);

        InitializeLayers();
    }

    /// <summary>
    /// Creates a MATCHA model using native layers for training and inference.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Default Configuration (MATCHA from ACL 2023):</b>
    /// - Based on Pix2Struct architecture
    /// - Variable-resolution patch encoding
    /// - Math-aware pre-training
    /// - Chart derendering capability
    /// - 18 encoder + 18 decoder layers
    /// </para>
    /// </remarks>
    public MATCHA(
        NeuralNetworkArchitecture<T> architecture,
        MATCHAOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new MATCHAOptions();
        _options.Validate();
        Options = _options;

        _useNativeMode = true;
        _encoderDim = _options.EncoderDim;
        _decoderDim = _options.DecoderDim;
        _encoderLayers = _options.EncoderLayers;
        _decoderLayers = _options.DecoderLayers;
        _numHeads = _options.NumHeads;
        _vocabSize = _options.VocabSize;
        _maxPatchesPerImage = _options.MaxPatchesPerImage;
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        ImageSize = _options.ImageSize;
        MaxSequenceLength = _options.MaxSequenceLength;

        // Native layers/embeddings are materialized on first use to avoid
        // constructor-time allocation for metadata and construction probes.
        if (Architecture.Layers is { Count: > 0 })
        {
            EnsureNativeInitialized();
        }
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

        var (encoderLayers, decoderLayers) = LayerHelper<T>.CreateDefaultMATCHALayers(
            encoderDim: _encoderDim,
            decoderDim: _decoderDim,
            encoderLayers: _encoderLayers,
            decoderLayers: _decoderLayers,
            numHeads: _numHeads,
            vocabSize: _vocabSize,
            maxPatchesPerImage: _maxPatchesPerImage);

        Layers.AddRange(encoderLayers);
        Layers.AddRange(decoderLayers);
    }

    private void EnsureNativeInitialized()
    {
        if (!_useNativeMode || _nativeLayersInitialized)
        {
            return;
        }

        BuildFromConstructionSequence(InitializeLayers);
        _nativeLayersInitialized = true;
        InvalidateParameterCountCache();
    }

    #endregion

    #region IDocumentQA Implementation

    /// <inheritdoc/>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question)
    {
        return AnswerQuestion(documentImage, question, 256, 0.0);
    }

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">Always: this network has no input for the question.</exception>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question, int maxAnswerLength, double temperature = 0.0)
    {
        throw QuestionsNotRead(nameof(MATCHA<T>));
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
            results[field] = AnswerQuestion(documentImage, $"What is the {field} shown in this chart?");
        return results;
    }

    #endregion

    #region ITableExtractor Implementation

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">Always: this network has no table output.</exception>
    public IEnumerable<TableRegion<T>> DetectTables(Tensor<T> documentImage)
    {
        throw TablesNotRead();
    }

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">Always: this network has no table output.</exception>
    public TableStructureResult<T> RecognizeStructure(Tensor<T> tableImage)
    {
        throw TablesNotRead();
    }

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">Always: this network has no table output.</exception>
    public IEnumerable<List<List<string>>> ExtractTableContent(Tensor<T> documentImage)
    {
        throw TablesNotRead();
    }

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">Always: this network has no table output.</exception>
    public string ExportTables(Tensor<T> documentImage, TableExportFormat format)
    {
        throw TablesNotRead();
    }

    // The network does not generate text step by step, so there is no table text to read.
    private static NotSupportedException TablesNotRead() => new(
        "MATCHA cannot read tables yet: this network does not generate the text a table would be read from.");

    #endregion

    #region IDocumentModel Implementation

    /// <inheritdoc/>
    public Tensor<T> EncodeDocument(Tensor<T> documentImage)
    {
        ValidateImageShape(documentImage);
        var preprocessed = PreprocessDocument(documentImage);
        return _useNativeMode
            ? ForwardAfterNativeInitialization(preprocessed)
            : RunOnnxInference(preprocessed);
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
        sb.AppendLine("MATCHA Model Summary");
        sb.AppendLine("====================");
        sb.AppendLine($"Mode: {(_useNativeMode ? "Native (Trainable)" : "ONNX (Inference)")}");
        sb.AppendLine($"Architecture: Pix2Struct-based with Math Pre-training");
        sb.AppendLine($"Encoder Dimension: {_encoderDim}");
        sb.AppendLine($"Decoder Dimension: {_decoderDim}");
        sb.AppendLine($"Encoder Layers: {_encoderLayers}");
        sb.AppendLine($"Decoder Layers: {_decoderLayers}");
        sb.AppendLine($"Attention Heads: {_numHeads}");
        sb.AppendLine($"Max Image Size: {ImageSize}x{ImageSize}");
        sb.AppendLine($"Max Patches: {_maxPatchesPerImage}");
        sb.AppendLine($"Max Sequence Length: {MaxSequenceLength}");
        sb.AppendLine($"Vocabulary Size: {_vocabSize}");
        sb.AppendLine($"Chart Understanding: Yes");
        sb.AppendLine($"Math-Aware: Yes");
        sb.AppendLine($"Total Layers: {Layers.Count}");
        return sb.ToString();
    }

    #endregion

    #region Preprocessing

    /// <summary>
    /// Applies MATCHA's preprocessing: per-image standardization, as the Pix2Struct image processor does
    /// (Lee et al. 2023; MatCha reuses it): <c>(x - mean) / max(std, 1 / sqrt(N))</c> over each whole page.
    /// </summary>
    protected override Tensor<T> ApplyDefaultPreprocessing(Tensor<T> rawImage)
        => Pix2Struct<T>.ResizeToPatchBudget(
            DocumentTensorOps.StandardizePerImage(Engine, EnsureBatchDimension(rawImage)), _maxPatchesPerImage, MatchaPatchSize);

    /// <summary>MatCha's (Pix2Struct's) patch size, the PatchEmbeddingLayer's in CreateDefaultMATCHALayers.</summary>
    private const int MatchaPatchSize = 16;

    /// <summary>
    /// Applies MATCHA's industry-standard postprocessing: pass-through (chart QA outputs are already final).
    /// </summary>
    protected override Tensor<T> ApplyDefaultPostprocessing(Tensor<T> modelOutput) => modelOutput;

    #endregion

    #region Serialization

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "MATCHA",
            Description = "MATCHA for chart understanding with math reasoning (ACL 2023)",
            FeatureCount = _encoderDim,
            Complexity = _encoderLayers + _decoderLayers,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "encoder_dim", _encoderDim },
                { "decoder_dim", _decoderDim },
                { "encoder_layers", _encoderLayers },
                { "decoder_layers", _decoderLayers },
                { "num_heads", _numHeads },
                { "vocab_size", _vocabSize },
                { "max_patches", _maxPatchesPerImage },
                { "image_size", ImageSize },
                { "use_native_mode", _useNativeMode }
            },
            ModelDataProvider = () => SafeSerializeMaterializedModel()
        };
    }

    private byte[] SafeSerializeMaterializedModel()
    {
        return _useNativeMode && !_nativeLayersInitialized
            ? Array.Empty<byte>()
            : SafeSerialize();
    }

    #endregion

    #region NeuralNetworkBase Implementation

    /// <inheritdoc />
    /// <remarks>
    /// MATCHA builds its encoder and decoder lists inside EnsureNativeInitialized, so in native mode there is nothing for the base to walk until that has run.
    /// <para>
    /// This replaces separate ParameterCount, GetParameters and SetParameters overrides that
    /// each ran the initializer and then called base. The base calls this hook from all of
    /// them, so the count, the vector, the restore and the chunks cannot observe different
    /// stages of construction.
    /// </para>
    /// </remarks>
    protected override void EnsureParametersReady()
    {
        if (_useNativeMode)
        {
            EnsureNativeInitialized();
        }
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        var preprocessed = PreprocessDocument(input);
        return _useNativeMode
            ? ForwardAfterNativeInitialization(preprocessed)
            : RunOnnxInference(preprocessed);
    }

    private Tensor<T> ForwardAfterNativeInitialization(Tensor<T> input)
    {
        EnsureNativeInitialized();
        return Forward(input);
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        EnsureNativeInitialized();
        return base.ForwardForTraining(PreprocessDocument(input));
    }

    /// <inheritdoc/>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (_useNativeMode)
        {
            EnsureNativeInitialized();
            input = PreprocessDocument(input);
        }

        return base.GetNamedLayerActivations(input);
    }

    // UpdateParameters is NOT overridden. It used to throw NotSupportedException; the base
    // implementation is virtual now and distributes a flat vector over the same enumeration
    // GetParameters folds, which this model already exposes correctly. The throw existed
    // because the member was ABSTRACT and demanded an answer -- 572 models answered it the
    // same way.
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
