using AiDotNet.LearningRateSchedulers;
using AiDotNet.ActivationFunctions;
using AiDotNet.Document.Interfaces;
using AiDotNet.Document.Options;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using Microsoft.ML.OnnxRuntime;
using AiDotNet.Validation;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.Document.PixelToSequence;

/// <summary>
/// Donut (Document Understanding Transformer) - OCR-free end-to-end document understanding model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Donut is an OCR-free model that directly converts document images to structured text outputs
/// without requiring a separate OCR stage. It uses a vision encoder (Swin Transformer) and
/// text decoder (BART) architecture.
/// </para>
/// <para>
/// <b>For Beginners:</b> Unlike traditional document AI which first extracts text using OCR
/// and then processes it, Donut looks directly at the document image pixels and generates
/// text output. This makes it:
///
/// - Simpler: No need for a separate OCR system
/// - More robust: Less affected by OCR errors
/// - End-to-end trainable: Can optimize for the final task directly
///
/// Donut is excellent for:
/// - Document parsing (invoices, receipts, forms)
/// - Information extraction
/// - Document question answering
/// - Document classification
///
/// Example usage:
/// <code>
/// var donut = new Donut&lt;float&gt;(architecture);
/// var result = donut.ParseDocument(documentImage, "invoice");
/// // Result is available in the returned value
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "OCR-free Document Understanding Transformer" (ECCV 2022)
/// https://arxiv.org/abs/2111.15664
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
[ResearchPaper("OCR-free Document Understanding Transformer", "https://doi.org/10.48550/arXiv.2111.15664", Year = 2022, Authors = "Geewook Kim, Teakgyu Hong, Moonbin Yim, JeongYeon Nam, Jinyoung Park, Jinyeong Yim, Wonseok Hwang, Sangdoo Yun, Dongyoon Han, Seunghyun Park")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4,
                Source = "Kim et al. 2022, Sec. 4: Adam with an initial pre-training learning rate of 1e-4, decreased as training progresses over 200K steps. No schedule is declared because the paper says only that the rate decreases, without naming a curve; fine-tuning selects a rate from 1e-5 to 1e-4, which is a range rather than a value.")]
public partial class Donut<T> : DocumentNeuralNetworkBase<T>, IOCRModel<T>, IDocumentQA<T>
{
    private readonly DonutOptions _options;

    #region Fields

    private bool _useNativeMode;

    private string? _onnxEncoderModelPath;
    private string? _onnxDecoderModelPath;
    private readonly ITokenizer _tokenizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private int _embedDim;
    private int _decoderHiddenDim;
    private int[] _depths;
    private int[] _numHeads;
    private int _windowSize;
    private int _patchSize;
    private int _mlpRatio;
    private int _vocabSize;
    private int _maxGenerationLength;
    private int _decoderHeads;
    private int _numDecoderLayers;

    // Native mode: the Swin encoder and the BART decoder as ONE encoder-decoder layer, the composite
    // Nougat and Pix2Struct already use. Training, Predict and generation therefore all run the real
    // image -> encoder -> cross-attending decoder graph. The previous layer-group lists ran the decoder
    // without the encoder memory, so every generation ignored the image, and the flat training chain
    // fed Swin features into the decoder's token embedding.
    private VisionEncoderDecoderLayer<T>? _encoderDecoder;

    // Image dimensions (donut-base: 2560×1920)
    private int ImageHeight { get; set; }
    private int ImageWidth { get; set; }

    private bool _nativeLayersInitialized;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override DocumentType SupportedDocumentTypes => DocumentType.All;

    /// <inheritdoc/>
    public override bool RequiresOCR => false;

    /// <inheritdoc/>
    public int ExpectedImageSize => ImageSize;

    /// <inheritdoc/>
    public IReadOnlyList<string> SupportedLanguages { get; } = ["en", "ko", "ja", "zh"];

    /// <inheritdoc/>
    public bool IsOCRFree => true;

    /// <summary>
    /// Gets the maximum generation length for output sequences.
    /// </summary>
    public int MaxGenerationLength => _maxGenerationLength;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Donut model with default configuration for native training.
    /// </summary>
    private const int DefaultImageHeight = 960;
    private const int DefaultImageWidth = 1280;
    private const int DefaultVocabSize = 57522;

    public Donut()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: DefaultImageHeight, inputWidth: DefaultImageWidth, inputDepth: 3,
            outputSize: DefaultVocabSize))
    {
    }

    /// <summary>
    /// Creates a Donut model using pre-trained ONNX models for inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="encoderPath">Path to the ONNX encoder model.</param>
    /// <param name="decoderPath">Path to the ONNX decoder model.</param>
    /// <param name="tokenizer">Tokenizer for text generation.</param>
    /// <param name="imageHeight">Input image height (default: 1920 for donut-base).</param>
    /// <param name="imageWidth">Input image width (default: 2560 for donut-base).</param>
    /// <param name="maxGenerationLength">Maximum output sequence length (default: 768).</param>
    /// <param name="embedDim">Initial embedding dimension (default: 128 for Swin-B).</param>
    /// <param name="depths">Depths of each Swin stage (default: {2,2,14,2} for donut-base).</param>
    /// <param name="numHeads">Attention heads per stage (default: {4,8,16,32}).</param>
    /// <param name="windowSize">Window size for attention (default: 10 for donut-base).</param>
    /// <param name="patchSize">Initial patch size (default: 4).</param>
    /// <param name="decoderHiddenDim">Decoder hidden dimension (default: 1024).</param>
    /// <param name="numDecoderLayers">Number of decoder layers (default: 4).</param>
    /// <param name="decoderHeads">Number of decoder attention heads (default: 16).</param>
    /// <param name="vocabSize">Vocabulary size (default: 57522).</param>
    /// <param name="optimizer">Optimizer for training (optional, Adam used if null).</param>
    /// <param name="lossFunction">Loss function (optional, CrossEntropyWithLogitsLoss is used if null).</param>
    /// <exception cref="ArgumentNullException">Thrown if paths or tokenizer is null.</exception>
    /// <exception cref="FileNotFoundException">Thrown if ONNX model files don't exist.</exception>
    public Donut(
        NeuralNetworkArchitecture<T> architecture,
        string encoderPath,
        string decoderPath,
        ITokenizer tokenizer,
        DonutOptions? options = null,
        int[]? depths = null,
        int[]? numHeads = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new DonutOptions();
        Options = _options;

        if (string.IsNullOrWhiteSpace(encoderPath))
            throw new ArgumentNullException(nameof(encoderPath));
        if (string.IsNullOrWhiteSpace(decoderPath))
            throw new ArgumentNullException(nameof(decoderPath));
        if (!File.Exists(encoderPath))
            throw new FileNotFoundException($"Encoder model not found: {encoderPath}", encoderPath);
        if (!File.Exists(decoderPath))
            throw new FileNotFoundException($"Decoder model not found: {decoderPath}", decoderPath);

        Guard.NotNull(tokenizer);
        _tokenizer = tokenizer;
        _useNativeMode = false;
        _onnxEncoderModelPath = encoderPath;
        _onnxDecoderModelPath = decoderPath;

        // Swin-B defaults from Donut paper
        _depths = depths ?? [2, 2, 14, 2];
        _numHeads = numHeads ?? [4, 8, 16, 32];
        // Validated after the path checks so a missing model file reports itself
        // as FileNotFoundException rather than being pre-empted by the options.
        _options.Validate();

        _embedDim = _options.EmbedDim;
        _windowSize = _options.WindowSize;
        _patchSize = _options.PatchSize;
        _mlpRatio = _options.MlpRatio;
        _decoderHiddenDim = _options.DecoderHiddenDim;
        _numDecoderLayers = _options.NumDecoderLayers;
        _decoderHeads = _options.DecoderHeads;
        _vocabSize = _options.VocabSize;
        _maxGenerationLength = _options.MaxGenerationLength;
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        ImageSize = Math.Max(_options.ImageHeight, _options.ImageWidth);
        ImageHeight = _options.ImageHeight;
        ImageWidth = _options.ImageWidth;
        MaxSequenceLength = _options.MaxGenerationLength;

        // Bound to the inherited encoder/decoder so IsOnnxMode and disposal see them. Raw private sessions were
        // never read by RunOnnxInference, so every ONNX entry point failed with "No ONNX model is loaded".
        OnnxEncoder = new OnnxModel<T>(encoderPath);
        OnnxDecoder = new OnnxModel<T>(decoderPath);

        InitializeLayers();
    }

    /// <summary>
    /// Creates a Donut model using native layers for training and inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="tokenizer">Tokenizer for text generation (optional).</param>
    /// <param name="imageHeight">Input image height (default: 1920 for donut-base).</param>
    /// <param name="imageWidth">Input image width (default: 2560 for donut-base).</param>
    /// <param name="maxGenerationLength">Maximum output sequence length (default: 768).</param>
    /// <param name="embedDim">Initial embedding dimension (default: 128 for Swin-B).</param>
    /// <param name="depths">Depths of each Swin stage (default: {2,2,14,2} for donut-base).</param>
    /// <param name="numHeads">Attention heads per stage (default: {4,8,16,32}).</param>
    /// <param name="windowSize">Window size for attention (default: 10 for donut-base).</param>
    /// <param name="patchSize">Initial patch size (default: 4).</param>
    /// <param name="mlpRatio">MLP expansion ratio (default: 4).</param>
    /// <param name="decoderHiddenDim">Decoder hidden dimension (default: 1024).</param>
    /// <param name="numDecoderLayers">Number of decoder layers (default: 4).</param>
    /// <param name="decoderHeads">Number of decoder attention heads (default: 16).</param>
    /// <param name="vocabSize">Vocabulary size (default: 57522).</param>
    /// <param name="optimizer">Optimizer for training (optional).</param>
    /// <param name="lossFunction">Loss function (optional).</param>
    /// <remarks>
    /// <para>
    /// <b>Default Configuration (donut-base from ECCV 2022 paper):</b>
    /// - Input: 2560×1920 RGB images
    /// - Encoder: Swin-B with depths {2,2,14,2}, 128 initial dim, window size 10
    /// - Decoder: 4-layer BART-style with 1024 hidden dim
    /// </para>
    /// </remarks>
    public Donut(
        NeuralNetworkArchitecture<T> architecture,
        DonutOptions? options = null,
        ITokenizer? tokenizer = null,
        int[]? depths = null,
        int[]? numHeads = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new DonutOptions();
        _options.Validate();
        Options = _options;

        _useNativeMode = true;
        _onnxEncoderModelPath = null;
        _onnxDecoderModelPath = null;

        // Swin-B defaults from Donut paper (ECCV 2022)
        _depths = depths ?? [2, 2, 14, 2];
        _numHeads = numHeads ?? [4, 8, 16, 32];
        _embedDim = _options.EmbedDim;
        _windowSize = _options.WindowSize;
        _patchSize = _options.PatchSize;
        _mlpRatio = _options.MlpRatio;
        _decoderHiddenDim = _options.DecoderHiddenDim;
        _numDecoderLayers = _options.NumDecoderLayers;
        _decoderHeads = _options.DecoderHeads;
        _vocabSize = _options.VocabSize;
        _maxGenerationLength = _options.MaxGenerationLength;

        ImageSize = Math.Max(_options.ImageHeight, _options.ImageWidth);
        ImageHeight = _options.ImageHeight;
        ImageWidth = _options.ImageWidth;
        MaxSequenceLength = _options.MaxGenerationLength;

        _tokenizer = tokenizer ?? LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.OPT);
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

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
        // In ONNX mode, layers are handled by ONNX runtime
        if (!_useNativeMode)
        {
            return;
        }

        Layers.Clear();
        _encoderDecoder = null;

        // Check if user provided custom layers via Architecture
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
            // Text generation needs the encoder-decoder split; a custom chain that supplies one keeps it.
            _encoderDecoder = Layers.OfType<VisionEncoderDecoderLayer<T>>().FirstOrDefault();
            return;
        }

        // Use LayerHelper to create default Donut layers (Swin-B encoder + BART decoder)
        var (encoderLayers, decoderLayers) = LayerHelper<T>.CreateDefaultDonutLayers(
            imageHeight: ImageHeight,
            imageWidth: ImageWidth,
            inputChannels: 3,
            embedDim: _embedDim,
            depths: _depths,
            numHeads: _numHeads,
            windowSize: _windowSize,
            patchSize: _patchSize,
            mlpRatio: _mlpRatio,
            decoderHiddenDim: _decoderHiddenDim,
            numDecoderLayers: _numDecoderLayers,
            decoderHeads: _decoderHeads,
            vocabSize: _vocabSize,
            maxGenerationLength: _maxGenerationLength);

        var decoder = decoderLayers.ToList();
        _encoderDecoder = new VisionEncoderDecoderLayer<T>(
            encoderLayers,
            (EmbeddingLayer<T>)decoder[0],
            decoder.Skip(1).Take(decoder.Count - 2),
            decoder[decoder.Count - 1],
            _vocabSize,
            _maxGenerationLength);
        Layers.Add(_encoderDecoder);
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

    #region IOCRModel Implementation

    /// <inheritdoc/>
    public OCRResult<T> RecognizeText(Tensor<T> documentImage)
    {
        ValidateImageShape(documentImage);

        var startTime = DateTime.UtcNow;

        var result = _useNativeMode
            ? RecognizeTextNative(documentImage)
            : RecognizeTextOnnx(documentImage);

        return new OCRResult<T>
        {
            FullText = result.FullText,
            Words = result.Words,
            Lines = result.Lines,
            Blocks = result.Blocks,
            AverageConfidence = result.AverageConfidence,
            ProcessingTimeMs = (DateTime.UtcNow - startTime).TotalMilliseconds
        };
    }

    /// <inheritdoc/>
    public OCRResult<T> RecognizeTextInRegion(Tensor<T> documentImage, Vector<T> region)
    {
        ValidateImageShape(documentImage);
        if (region is null)
            throw new ArgumentNullException(nameof(region));

        var cropped = CropImageToRegion(documentImage, region);
        return RecognizeText(cropped);
    }

    private Tensor<T> CropImageToRegion(Tensor<T> image, Vector<T> region)
    {
        if (region.Length < 4)
            throw new ArgumentException("Region must be [x1, y1, x2, y2].", nameof(region));

        double x1Norm = NumOps.ToDouble(region[0]);
        double y1Norm = NumOps.ToDouble(region[1]);
        double x2Norm = NumOps.ToDouble(region[2]);
        double y2Norm = NumOps.ToDouble(region[3]);

        if (double.IsNaN(x1Norm) || double.IsNaN(y1Norm) || double.IsNaN(x2Norm) || double.IsNaN(y2Norm)
            || double.IsInfinity(x1Norm) || double.IsInfinity(y1Norm)
            || double.IsInfinity(x2Norm) || double.IsInfinity(y2Norm))
        {
            throw new ArgumentOutOfRangeException(nameof(region), "Region values must be finite.");
        }

        if (x1Norm < 0 || x1Norm > 1 || x2Norm < 0 || x2Norm > 1 || y1Norm < 0 || y1Norm > 1 || y2Norm < 0 || y2Norm > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(region), "Region values must be normalized to [0,1].");
        }

        if (x2Norm <= x1Norm || y2Norm <= y1Norm)
        {
            throw new ArgumentException("Region coordinates must define a positive area.", nameof(region));
        }

        int height = image.Shape[^2];
        int width = image.Shape[^1];

        int startX = Math.Max(0, (int)Math.Floor(x1Norm * width));
        int startY = Math.Max(0, (int)Math.Floor(y1Norm * height));
        int endX = Math.Min(width, (int)Math.Ceiling(x2Norm * width));
        int endY = Math.Min(height, (int)Math.Ceiling(y2Norm * height));

        int cropWidth = endX - startX;
        int cropHeight = endY - startY;
        if (cropWidth <= 0 || cropHeight <= 0)
            throw new ArgumentException("Region crop resulted in empty area.", nameof(region));

        if (image.Rank == 3)
            return Engine.TensorSlice(image, new[] { 0, startY, startX }, new[] { image.Shape[0], cropHeight, cropWidth }).Clone();

        if (image.Rank == 4)
            return Engine.TensorSlice(image, new[] { 0, 0, startY, startX },
                new[] { image.Shape[0], image.Shape[1], cropHeight, cropWidth }).Clone();

        throw new ArgumentException($"Expected 3D or 4D tensor, got {image.Rank}D.", nameof(image));
    }

    private OCRResult<T> RecognizeTextNative(Tensor<T> image)
    {
        var encodedImage = EncodeImage(image);
        var (generatedText, confidence) = GenerateText(encodedImage, "<s_ocr>");
        generatedText = CleanGeneratedText(generatedText);

        return new OCRResult<T>
        {
            FullText = generatedText,
            Words = [],
            Lines = [],
            Blocks = [],
            AverageConfidence = confidence
        };
    }

    private OCRResult<T> RecognizeTextOnnx(Tensor<T> image)
    {
        if (OnnxEncoder is null || OnnxDecoder is null)
            throw new InvalidOperationException("ONNX sessions not initialized.");

        var preprocessed = PreprocessDocument(image);
        var encoderOutput = RunEncoderOnnx(preprocessed);
        var (generatedText, confidence) = GenerateTextOnnx(encoderOutput, "<s_ocr>");
        generatedText = CleanGeneratedText(generatedText);

        return new OCRResult<T>
        {
            FullText = generatedText,
            Words = [],
            Lines = [],
            Blocks = [],
            AverageConfidence = confidence
        };
    }

    #endregion

    #region IDocumentQA Implementation

    /// <inheritdoc/>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question)
    {
        return AnswerQuestion(documentImage, question, _maxGenerationLength, 0.0);
    }

    /// <inheritdoc/>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question, int maxAnswerLength, double temperature = 0.0)
    {
        ValidateImageShape(documentImage);

        var startTime = DateTime.UtcNow;

        // Create prompt for VQA
        string prompt = $"<s_docvqa><s_question>{question}</s_question><s_answer>";

        var result = _useNativeMode
            ? AnswerQuestionNative(documentImage, prompt, maxAnswerLength, temperature)
            : AnswerQuestionOnnx(documentImage, prompt, maxAnswerLength, temperature);

        return new DocumentQAResult<T>
        {
            Answer = result.Answer,
            Confidence = result.Confidence,
            ConfidenceValue = result.ConfidenceValue,
            Evidence = result.Evidence,
            AlternativeAnswers = result.AlternativeAnswers,
            ProcessingTimeMs = (DateTime.UtcNow - startTime).TotalMilliseconds,
            Question = question
        };
    }

    private DocumentQAResult<T> AnswerQuestionNative(Tensor<T> image, string prompt, int maxLength, double temperature)
    {
        var encodedImage = EncodeImage(image);
        var (answer, confidence) = GenerateText(encodedImage, prompt, maxLength, temperature);

        // Extract answer from generated text (remove special tokens)
        answer = CleanGeneratedText(answer);

        return new DocumentQAResult<T>
        {
            Answer = answer,
            Confidence = confidence
        };
    }

    private DocumentQAResult<T> AnswerQuestionOnnx(Tensor<T> image, string prompt, int maxLength, double temperature)
    {
        if (OnnxEncoder is null || OnnxDecoder is null)
            throw new InvalidOperationException("ONNX sessions not initialized.");

        var preprocessed = PreprocessDocument(image);
        var encoderOutput = RunEncoderOnnx(preprocessed);
        var (answer, confidence) = GenerateTextOnnx(encoderOutput, prompt, maxLength, temperature);

        answer = CleanGeneratedText(answer);

        return new DocumentQAResult<T>
        {
            Answer = answer,
            Confidence = confidence
        };
    }

    /// <inheritdoc/>
    public IEnumerable<DocumentQAResult<T>> AnswerQuestions(Tensor<T> documentImage, IEnumerable<string> questions)
    {
        // Encode image once and reuse for all questions
        ValidateImageShape(documentImage);

        foreach (var question in questions)
        {
            yield return AnswerQuestion(documentImage, question);
        }
    }

    /// <inheritdoc/>
    public Dictionary<string, DocumentQAResult<T>> ExtractFields(Tensor<T> documentImage, IEnumerable<string> fieldPrompts)
    {
        var results = new Dictionary<string, DocumentQAResult<T>>();

        foreach (var field in fieldPrompts)
        {
            var question = $"What is the {field}?";
            results[field] = AnswerQuestion(documentImage, question);
        }

        return results;
    }

    #endregion

    #region Document Parsing

    /// <summary>
    /// Parses a document and returns structured output based on the document type.
    /// </summary>
    /// <param name="documentImage">The document image tensor.</param>
    /// <param name="documentType">The type of document (e.g., "invoice", "receipt", "form").</param>
    /// <returns>Parsed document content as structured text.</returns>
    public string ParseDocument(Tensor<T> documentImage, string documentType)
    {
        ValidateImageShape(documentImage);

        string prompt = $"<s_{documentType}>";

        if (_useNativeMode)
        {
            var encodedImage = EncodeImage(documentImage);
            return GenerateText(encodedImage, prompt).Text;
        }
        else
        {
            var preprocessed = PreprocessDocument(documentImage);
            var encoderOutput = RunEncoderOnnx(preprocessed);
            return GenerateTextOnnx(encoderOutput, prompt).Text;
        }
    }

    #endregion

    #region IDocumentModel Implementation

    /// <inheritdoc/>
    public Tensor<T> EncodeDocument(Tensor<T> documentImage)
    {
        ValidateImageShape(documentImage);
        return EncodeImage(documentImage);
    }

    /// <inheritdoc/>
    public void ValidateInputShape(Tensor<T> documentImage)
    {
        ValidateImageShape(documentImage);
    }

    /// <inheritdoc/>
    public string GetModelSummary()
    {
        // Calculate encoder output dimension (after all merging: embedDim * 2^3 = embedDim * 8)
        int encoderOutputDim = _embedDim * 8;
        int totalEncoderLayers = _depths.Sum();

        var sb = new System.Text.StringBuilder();
        sb.AppendLine("Donut Model Summary");
        sb.AppendLine("===================");
        sb.AppendLine($"Mode: {(_useNativeMode ? "Native (Trainable)" : "ONNX (Inference)")}");
        sb.AppendLine($"Architecture: Swin-B Encoder + BART Decoder");
        sb.AppendLine();
        sb.AppendLine("Encoder (Swin Transformer-B):");
        sb.AppendLine($"  Initial Embed Dimension: {_embedDim}");
        sb.AppendLine($"  Final Output Dimension: {encoderOutputDim}");
        sb.AppendLine($"  Stage Depths: [{string.Join(", ", _depths)}] = {totalEncoderLayers} blocks");
        sb.AppendLine($"  Attention Heads: [{string.Join(", ", _numHeads)}]");
        sb.AppendLine($"  Window Size: {_windowSize}");
        sb.AppendLine($"  Patch Size: {_patchSize}");
        sb.AppendLine($"  MLP Ratio: {_mlpRatio}");
        sb.AppendLine();
        sb.AppendLine("Decoder (BART-style):");
        sb.AppendLine($"  Hidden Dimension: {_decoderHiddenDim}");
        sb.AppendLine($"  Number of Layers: {_numDecoderLayers}");
        sb.AppendLine($"  Attention Heads: {_decoderHeads}");
        sb.AppendLine();
        sb.AppendLine($"Input Image Size: {ImageWidth}x{ImageHeight}");
        sb.AppendLine($"Vocabulary Size: {_vocabSize}");
        sb.AppendLine($"Max Generation Length: {_maxGenerationLength}");
        sb.AppendLine($"Total Layers: {Layers.Count}");
        sb.AppendLine($"OCR-Free: {IsOCRFree}");
        sb.AppendLine($"Supported Languages: {string.Join(", ", SupportedLanguages)}");
        return sb.ToString();
    }

    #endregion

    #region Core Processing

    private Tensor<T> EncodeImage(Tensor<T> image)
    {
        var preprocessed = PreprocessDocument(image);

        if (_useNativeMode)
        {
            // Generation entry points (AnswerQuestion, ParseDocument, RecognizeText, EncodeDocument) reach the layers
            // through here, not PredictCore, so they must build the lazily-constructed native stack themselves: on a
            // fresh model they threw "requires a VisionEncoderDecoderLayer" (#3009).
            EnsureNativeInitialized();
            return RequireEncoderDecoder().Encode(preprocessed);
        }
        else
        {
            return RunEncoderOnnx(preprocessed);
        }
    }

    private Tensor<T> RunEncoderOnnx(Tensor<T> input)
    {
        var encoder = OnnxEncoder ?? throw new InvalidOperationException("Encoder session not initialized.");
        // The exported Swin encoder takes the page (pixel_values) and returns last_hidden_state.
        return encoder.Run(input);
    }

    /// <summary>
    /// One decoder step through the exported decoder: the tokens so far (input_ids, int64 per the model's metadata)
    /// cross-attending to the encoded page (encoder_hidden_states). Returns the logits [batch, seq, vocab].
    /// </summary>
    private Tensor<T> DecodeStepOnnx(Tensor<T> encoderOutput, List<int> tokens)
    {
        var decoder = OnnxDecoder ?? throw new InvalidOperationException("Decoder session not initialized.");
        var inputNames = decoder.Metadata.Inputs.Select(i => i.Name).ToList();
        string idsName = inputNames.FirstOrDefault(n => n.IndexOf("input_ids", StringComparison.OrdinalIgnoreCase) >= 0)
            ?? throw new InvalidOperationException(
                "The Donut decoder model has no input_ids input; its inputs are: " + string.Join(", ", inputNames) + ".");
        string encoderName = inputNames.FirstOrDefault(n => n.IndexOf("encoder_hidden_states", StringComparison.OrdinalIgnoreCase) >= 0)
            ?? throw new InvalidOperationException(
                "The Donut decoder model has no encoder_hidden_states input; its inputs are: " + string.Join(", ", inputNames) + ".");

        var ids = new Tensor<int>(tokens.ToArray(), new[] { 1, tokens.Count }).Cast<T>();

        var outputs = decoder.Run(new Dictionary<string, Tensor<T>> { [idsName] = ids, [encoderName] = encoderOutput });
        return outputs.TryGetValue("logits", out var logits) ? logits : outputs.Values.First();
    }

    /// <summary>
    /// Generates from <paramref name="prompt"/> until EOS or the length cap: greedy at temperature 0 (Donut's
    /// decoding), sampled otherwise. The confidence is the mean softmax probability of the generated tokens (0
    /// when none is generated).
    /// </summary>
    private (string Text, T Confidence) GenerateText(Tensor<T> encoderOutput, string prompt, int maxLength = -1, double temperature = 0.0)
    {
        if (maxLength < 0) maxLength = _maxGenerationLength;

        var generatedTokens = EncodePrompt(prompt);
        int promptLength = generatedTokens.Count;

        // End-of-sequence token ID (commonly 2 for many models)
        const int eosTokenId = 2;

        // Donut's decoding is greedy: argmax of the last position, fed back until EOS or the length cap.
        var encoderDecoder = RequireEncoderDecoder();
        var probabilities = new List<T>();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        for (int i = 0; i < maxLength && generatedTokens.Count < _maxGenerationLength; i++)
        {
            var decoderIds = new Tensor<int>(generatedTokens.ToArray(), new[] { 1, generatedTokens.Count }).Cast<T>();

            // Cross-attends to the encoded page at every step.
            var decoderOutput = encoderDecoder.Decode(encoderOutput, decoderIds);

            var (nextToken, probability) = NextToken(decoderOutput, temperature);

            if (nextToken == eosTokenId)
                break;

            generatedTokens.Add(nextToken);
            probabilities.Add(probability);
        }

        return (DecodeGenerated(generatedTokens, promptLength), DocumentTensorOps.Mean(Engine, probabilities.ToArray()));
    }

    private (string Text, T Confidence) GenerateTextOnnx(Tensor<T> encoderOutput, string prompt, int maxLength = -1, double temperature = 0.0)
    {
        if (maxLength < 0) maxLength = _maxGenerationLength;

        // The same greedy loop as the native path, one exported-decoder call per step: argmax of the last position,
        // fed back until EOS or the length cap.
        var generatedTokens = EncodePrompt(prompt);
        int promptLength = generatedTokens.Count;
        const int eosTokenId = 2;
        var probabilities = new List<T>();
        for (int i = 0; i < maxLength && generatedTokens.Count < _maxGenerationLength; i++)
        {
            var (nextToken, probability) = NextToken(DecodeStepOnnx(encoderOutput, generatedTokens), temperature);
            if (nextToken == eosTokenId)
                break;
            generatedTokens.Add(nextToken);
            probabilities.Add(probability);
        }

        return (DecodeGenerated(generatedTokens, promptLength), DocumentTensorOps.Mean(Engine, probabilities.ToArray()));
    }

    /// <summary>
    /// The decoder prompt as token IDs, the way HF Donut builds <c>decoder_input_ids</c>: each task token
    /// (<c>&lt;s_docvqa&gt;</c>, <c>&lt;s_question&gt;</c>, <c>&lt;/s_question&gt;</c>, <c>&lt;s_answer&gt;</c>,
    /// <c>&lt;s_ocr&gt;</c>, <c>&lt;s_{documentType}&gt;</c>, ...) is one special token, and the text between them is
    /// tokenized without BOS/EOS (<c>tokenizer(prompt, add_special_tokens=False)</c>).
    /// </summary>
    /// <remarks>
    /// A task token the tokenizer does not know is added to its vocabulary as an additional special token, as
    /// Donut's fine-tuning recipe does (<c>tokenizer.add_special_tokens({"additional_special_tokens": ...})</c>,
    /// then <c>resize_token_embeddings</c>; the decoder vocabulary here is sized for them). The default OPT
    /// tokenizer had none of them, so <c>&lt;s_docvqa&gt;</c> was BPE text and decoded back as "sdocvqa" (#3009).
    /// </remarks>
    private List<int> EncodePrompt(string prompt)
    {
        var ids = new List<int>();
        var textOptions = new AiDotNet.Tokenization.Models.EncodingOptions { AddSpecialTokens = false };
        foreach (var piece in RegexHelper.Split(prompt, TaskTokenPattern))
        {
            if (piece.Length == 0) continue;
            if (RegexHelper.IsMatch(piece, "^" + TaskTokenPattern + "$"))
                ids.Add(TaskTokenId(piece));
            else
                ids.AddRange(_tokenizer.Encode(piece, textOptions).TokenIds);
        }

        return ids;
    }

    /// <summary>A Donut task / field token: <c>&lt;s_name&gt;</c> or <c>&lt;/s_name&gt;</c>.</summary>
    private const string TaskTokenPattern = @"(</?s_[^<>\s]+>)";

    private int TaskTokenId(string token)
    {
        var vocabulary = _tokenizer.Vocabulary;
        if (!vocabulary.ContainsToken(token))
        {
            vocabulary.AddToken(token);
            if (!_tokenizer.SpecialTokens.AdditionalSpecialTokens.Contains(token))
                _tokenizer.SpecialTokens.AdditionalSpecialTokens.Add(token);
        }

        int id = vocabulary.GetTokenId(token);
        if (id >= _vocabSize)
            throw new InvalidOperationException(
                $"The task token {token} has id {id}, outside the decoder vocabulary of {_vocabSize}. Raise " +
                "DonutOptions.VocabSize to cover the tokenizer's vocabulary plus the task tokens.");
        return id;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Task tokens get the next free vocabulary ID on first use, so their IDs depend on the order the prompts were
    /// seen. The decoder learns a row per ID, so a saved model records each registered task token with its ID and a
    /// restored model registers them in the same order before any prompt runs; a tokenizer that would give a saved
    /// token a different ID is rejected instead of conditioning on the wrong task row.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareObject<string[]>(
            "Donut.TaskTokenIds",
            EncodeTaskTokens,
            RestoreTaskTokens);
    }

    private string[]? EncodeTaskTokens()
    {
        var vocabulary = _tokenizer.Vocabulary;
        var entries = _tokenizer.SpecialTokens.AdditionalSpecialTokens
            .Where(token => RegexHelper.IsMatch(token, "^" + TaskTokenPattern + "$") && vocabulary.ContainsToken(token))
            .Select(token => vocabulary.GetTokenId(token).ToString(System.Globalization.CultureInfo.InvariantCulture) + "\t" + token)
            .ToArray();
        return entries.Length == 0 ? null : entries;
    }

    private void RestoreTaskTokens(string[]? entries)
    {
        if (entries is null) return;
        var vocabulary = _tokenizer.Vocabulary;
        foreach (var entry in entries)
        {
            int tab = entry.IndexOf('\t');
            if (tab <= 0)
                throw new InvalidOperationException($"Malformed Donut task-token entry '{entry}'.");
            int savedId = int.Parse(entry.Substring(0, tab), System.Globalization.CultureInfo.InvariantCulture);
            string token = entry.Substring(tab + 1);
            int id = TaskTokenId(token);
            if (id != savedId)
                throw new InvalidOperationException(
                    $"The saved Donut model learned task token {token} as id {savedId}, but this tokenizer assigns it " +
                    $"id {id}. Load the model with the tokenizer it was trained with.");
        }
    }

    /// <summary>
    /// Only the generated continuation, as HF Donut's <c>batch_decode</c> of the new tokens: the prompt is not echoed
    /// back. Task and field tokens are kept so a structured parse keeps its <c>&lt;s_field&gt;value&lt;/s_field&gt;</c>
    /// markup; <see cref="CleanGeneratedText"/> strips them for plain answers.
    /// </summary>
    private string DecodeGenerated(List<int> tokens, int promptLength)
    {
        var continuation = tokens.Skip(promptLength).ToList();
        if (continuation.Count == 0) return string.Empty;

        var text = _tokenizer.Decode(continuation, skipSpecialTokens: false);
        foreach (var marker in new[] { _tokenizer.SpecialTokens.EosToken, _tokenizer.SpecialTokens.PadToken, _tokenizer.SpecialTokens.BosToken })
        {
            if (!string.IsNullOrEmpty(marker)) text = text.Replace(marker, string.Empty);
        }

        return text.Trim();
    }

    private VisionEncoderDecoderLayer<T> RequireEncoderDecoder() => _encoderDecoder
        ?? throw new InvalidOperationException(
            "Donut generation requires a VisionEncoderDecoderLayer; the custom Architecture.Layers supplied none.");

    /// <summary>
    /// The next token from the last position's logits and its softmax probability: the argmax at temperature 0,
    /// a temperature sample otherwise.
    /// </summary>
    internal (int Token, T Probability) NextToken(Tensor<T> logits, double temperature)
    {
        if (logits.Shape.Length < 3)
        {
            throw new InvalidOperationException(
                $"Expected logits.Shape to be [batch, seq, vocab], got rank {logits.Shape.Length}.");
        }

        int seqLen = logits.Shape[1];
        if (seqLen <= 0 || _vocabSize <= 0)
        {
            throw new InvalidOperationException(
                $"Invalid logits.Shape or vocab size: logits.Shape[1]={seqLen}, _vocabSize={_vocabSize}.");
        }

        int vocabStart = (seqLen - 1) * _vocabSize;
        if (vocabStart < 0 || vocabStart >= logits.Data.Length || vocabStart + _vocabSize > logits.Data.Length)
        {
            throw new InvalidOperationException(
                $"Invalid vocabStart={vocabStart} for logits.Data length {logits.Data.Length} and _vocabSize={_vocabSize}.");
        }

        var last = Engine.TensorSlice(Engine.Reshape(logits, new[] { logits.Length }), new[] { vocabStart }, new[] { _vocabSize });
        var row = Engine.Reshape(last, new[] { 1, _vocabSize });
        var (tokens, probabilities) = temperature > 0.0
            ? DocumentTensorOps.SampleWithProbabilities(Engine, row, NumOps.FromDouble(temperature), RandomHelper.Shared.Next())
            : DocumentTensorOps.GreedyWithProbabilities(Engine, row);
        return (tokens[0], probabilities.Data.Span[0]);
    }

    private static string CleanGeneratedText(string text)
    {
        // Remove special tokens
        text = text.Replace("<s>", "").Replace("</s>", "");
        text = RegexHelper.Replace(text, @"<s_\w+>", "");
        text = RegexHelper.Replace(text, @"</s_\w+>", "");
        return text.Trim();
    }

    #endregion

    #region Preprocessing

    /// <summary>
    /// Applies Donut's industry-standard preprocessing: normalize to [-1, 1].
    /// </summary>
    /// <remarks>
    /// Donut (Document Understanding Transformer) uses mean=0.5, std=0.5 normalization
    /// (NAVER paper). Expects large input images (2560x1920 typical).
    /// </remarks>
    protected override Tensor<T> ApplyDefaultPreprocessing(Tensor<T> rawImage)
        => DocumentTensorOps.NormalizeChannels(Engine, EnsureBatchDimension(rawImage),
            DocumentTensorOps.HalfStatistics, DocumentTensorOps.HalfStatistics);

    /// <summary>
    /// Applies Donut's industry-standard postprocessing: pass-through (autoregressive outputs are already final).
    /// </summary>
    protected override Tensor<T> ApplyDefaultPostprocessing(Tensor<T> modelOutput)
    {
        return modelOutput;
    }

    #endregion

    #region Serialization

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        int encoderOutputDim = _embedDim * 8;
        int totalEncoderLayers = _depths.Sum();

        return new ModelMetadata<T>
        {
            Name = "Donut",
            Description = "OCR-free Document Understanding Transformer with Swin-B encoder (ECCV 2022)",
            FeatureCount = encoderOutputDim,
            Complexity = totalEncoderLayers + _numDecoderLayers,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "embed_dim", _embedDim },
                { "encoder_output_dim", encoderOutputDim },
                { "decoder_hidden_dim", _decoderHiddenDim },
                { "depths", string.Join(",", _depths) },
                { "num_heads_per_stage", string.Join(",", _numHeads) },
                { "decoder_heads", _decoderHeads },
                { "num_decoder_layers", _numDecoderLayers },
                { "window_size", _windowSize },
                { "patch_size", _patchSize },
                { "mlp_ratio", _mlpRatio },
                { "vocab_size", _vocabSize },
                { "max_generation_length", _maxGenerationLength },
                { "image_height", ImageHeight },
                { "image_width", ImageWidth },
                { "use_native_mode", _useNativeMode },
                { "ocr_free", IsOCRFree }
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

    /// <inheritdoc/>


    #endregion

    #region NeuralNetworkBase Implementation

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        var preprocessed = PreprocessDocument(input);

        if (_useNativeMode)
        {
            EnsureNativeInitialized();
            // The layer graph: encoder, then the decoder's first step from BOS. This returned the encoder
            // features alone before, and preprocessed the page a second time on the way.
            return Forward(preprocessed);
        }
        else
        {
            // The native graph's contract: the encoder, then the decoder's first step from BOS. The inherited
            // RunOnnxInference would feed the encoder output to the decoder as its only input, which the exported
            // decoder (input_ids + encoder_hidden_states) cannot take.
            var encoded = RunEncoderOnnx(preprocessed);
            // The same zero-valued, one-position decoder prompt the native layer uses for this path.
            return DecodeStepOnnx(encoded, new List<int> { 0 });
        }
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

    /// <summary>
    /// A native Donut builds its layers on first use (EnsureNativeInitialized), so until then its weights
    /// are deferred rather than absent; report them the way a lazily sized layer does.
    /// </summary>
    public override bool HasUninitializedParameters
        => (_useNativeMode && !_nativeLayersInitialized) || base.HasUninitializedParameters;
    #endregion

    #region Disposal

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        // The ONNX encoder and decoder are the inherited OnnxEncoder/OnnxDecoder, which the base disposes.
        base.Dispose(disposing);
    }

    #endregion
}



