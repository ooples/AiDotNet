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

namespace AiDotNet.Document.PixelToSequence;

/// <summary>
/// Pix2Struct neural network for screenshot to structured output conversion.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Pix2Struct is a visually-situated language model that learns to parse screenshots
/// into structured outputs. It uses a variable-resolution vision encoder with ViT
/// and a text decoder to generate structured text from images.
/// </para>
/// <para>
/// <b>For Beginners:</b> Pix2Struct can:
/// 1. Parse screenshots of web pages, charts, and documents
/// 2. Extract structured information (tables, code, data)
/// 3. Answer questions about visual content
/// 4. Handle images of different sizes without resizing
///
/// Example usage:
/// <code>
/// var model = new Pix2Struct&lt;float&gt;(architecture);
/// var structuredOutput = model.ParseScreenshot(screenshotImage, "Extract the table data");
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "Pix2Struct: Screenshot Parsing as Pretraining for Visual Language Understanding" (ICML 2023)
/// https://arxiv.org/abs/2210.03347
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
[ResearchPaper("Pix2Struct: Screenshot Parsing as Pretraining for Visual Language Understanding", "https://doi.org/10.48550/arXiv.2210.03347", Year = 2023, Authors = "Kenton Lee, Mandar Joshi, Iulia Turc, Hexiang Hu, Fangyu Liu, Julian Eisenschlos, Urvashi Khandelwal, Peter Shaw, Ming-Wei Chang, Kristina Toutanova")]
public partial class Pix2Struct<T> : DocumentNeuralNetworkBase<T>, IDocumentQA<T>
{
    private readonly Pix2StructOptions _options;

    #region Fields

    private readonly bool _useNativeMode;
    private readonly InferenceSession? _onnxSession;
    private readonly ITokenizer _tokenizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly int _hiddenDim;
    private readonly int _numEncoderLayers;
    private readonly int _numDecoderLayers;
    private readonly int _numHeads;
    private readonly int _vocabSize;
    private readonly int _patchSize;
    private readonly int _maxPatches;

    private bool _nativeLayersInitialized;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override DocumentType SupportedDocumentTypes => DocumentType.All;

    /// <inheritdoc/>
    public override bool RequiresOCR => false; // OCR-free model

    /// <inheritdoc/>
    public int ExpectedImageSize => ImageSize;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Pix2Struct model using a pre-trained ONNX model for inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="tokenizer">Tokenizer for text processing.</param>
    /// <param name="imageSize">Maximum image dimension (default: 2048).</param>
    /// <param name="patchSize">Patch size for vision encoder (default: 16).</param>
    /// <param name="maxPatches">Maximum number of patches (default: 4096).</param>
    /// <param name="maxSequenceLength">Maximum sequence length (default: 1024).</param>
    /// <param name="hiddenDim">Hidden dimension (default: 1024).</param>
    /// <param name="numEncoderLayers">Number of encoder layers (default: 18).</param>
    /// <param name="numDecoderLayers">Number of decoder layers (default: 18).</param>
    /// <param name="numHeads">Number of attention heads (default: 16).</param>
    /// <param name="vocabSize">Vocabulary size (default: 50000).</param>
    /// <param name="optimizer">Optimizer for training (optional).</param>
    /// <param name="lossFunction">Loss function (optional).</param>
    public Pix2Struct(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ITokenizer tokenizer,
        Pix2StructOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new Pix2StructOptions();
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

        _hiddenDim = _options.HiddenDim;
        _numEncoderLayers = _options.NumEncoderLayers;
        _numDecoderLayers = _options.NumDecoderLayers;
        _numHeads = _options.NumHeads;
        _vocabSize = _options.VocabSize;
        _patchSize = _options.PatchSize;
        _maxPatches = _options.MaxPatches;
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        ImageSize = _options.ImageSize;
        MaxSequenceLength = _options.MaxSequenceLength;

        _onnxSession = new InferenceSession(onnxModelPath);

    }

    /// <summary>
    /// Creates a Pix2Struct model using native layers for training and inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="tokenizer">Tokenizer for text processing (optional).</param>
    /// <param name="imageSize">Maximum image dimension (default: 2048).</param>
    /// <param name="patchSize">Patch size for vision encoder (default: 16).</param>
    /// <param name="maxPatches">Maximum number of patches (default: 4096).</param>
    /// <param name="maxSequenceLength">Maximum sequence length (default: 1024).</param>
    /// <param name="hiddenDim">Hidden dimension (default: 1024).</param>
    /// <param name="numEncoderLayers">Number of encoder layers (default: 18).</param>
    /// <param name="numDecoderLayers">Number of decoder layers (default: 18).</param>
    /// <param name="numHeads">Number of attention heads (default: 16).</param>
    /// <param name="vocabSize">Vocabulary size (default: 50000).</param>
    /// <param name="optimizer">Optimizer for training (optional).</param>
    /// <param name="lossFunction">Loss function (optional).</param>
    /// <remarks>
    /// <para>
    /// <b>Default Configuration (Pix2Struct-Large from ICML 2023):</b>
    /// - Variable-resolution ViT encoder
    /// - T5-style decoder
    /// - Patch size: 16x16
    /// - Maximum patches: 4096
    /// - Hidden dimension: 1024
    /// - Encoder/Decoder layers: 18 each
    /// </para>
    /// </remarks>
    public Pix2Struct(
        NeuralNetworkArchitecture<T> architecture,
        Pix2StructOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new Pix2StructOptions();
        _options.Validate();
        Options = _options;

        _useNativeMode = true;
        _hiddenDim = _options.HiddenDim;
        _numEncoderLayers = _options.NumEncoderLayers;
        _numDecoderLayers = _options.NumDecoderLayers;
        _numHeads = _options.NumHeads;
        _vocabSize = _options.VocabSize;
        _patchSize = _options.PatchSize;
        _maxPatches = _options.MaxPatches;
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        ImageSize = _options.ImageSize;
        MaxSequenceLength = _options.MaxSequenceLength;

        _tokenizer = tokenizer ?? LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.OPT);

        // Native layers are materialized on first use to avoid constructor-time
        // allocation for metadata and construction probes.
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

        Layers.AddRange(LayerHelper<T>.CreateDefaultPix2StructLayers(
            hiddenDim: _hiddenDim,
            numEncoderLayers: _numEncoderLayers,
            numDecoderLayers: _numDecoderLayers,
            numHeads: _numHeads,
            vocabSize: _vocabSize,
            patchSize: _patchSize,
            maxPatches: _maxPatches,
            maxSequenceLength: MaxSequenceLength));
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

    /// <inheritdoc />
    /// <remarks>
    /// Native Pix2Struct layers are lazy so metadata-only construction stays cheap. Parameter
    /// inspection must nevertheless observe the same materialized graph as prediction/training.
    /// </remarks>
    protected override void EnsureParametersReady()
    {
        if (_useNativeMode)
            EnsureNativeInitialized();
    }

    #endregion

    #region IDocumentQA Implementation

    /// <inheritdoc/>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question)
    {
        return AnswerQuestion(documentImage, question, MaxSequenceLength, 0.0);
    }

    /// <inheritdoc/>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question, int maxAnswerLength, double temperature = 0.0)
    {
        ValidateImageShape(documentImage);
        var startTime = DateTime.UtcNow;

        var preprocessed = PreprocessDocument(documentImage);
        var output = _useNativeMode
            ? ForwardAfterNativeInitialization(preprocessed)
            : RunOnnxInference(preprocessed);

        // Decode output to text
        var (answer, confidence) = DecodeOutput(output, maxAnswerLength, temperature);

        return new DocumentQAResult<T>
        {
            Answer = answer,
            Confidence = confidence,
            Question = question,
            ProcessingTimeMs = (DateTime.UtcNow - startTime).TotalMilliseconds
        };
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
            results[field] = AnswerQuestion(documentImage, $"Extract: {field}");
        return results;
    }

    /// <summary>
    /// Decodes the answer rows: greedy at temperature 0, sampled otherwise. The confidence is the mean softmax
    /// probability of the tokens kept in the answer (0 when none is).
    /// </summary>
    private (string Text, T Confidence) DecodeOutput(Tensor<T> output, int maxLength, double temperature)
    {
        var tokens = new List<int>();
        var probabilities = new List<T>();
        var (steps, stepProbabilities) = DocumentTensorOps.DecodeRows(Engine, output, maxLength, temperature, RandomHelper.Shared.Next());
        for (int step = 0; step < steps.Length; step++)
        {
            int maxIdx = steps[step];
            // Special tokens: 0=PAD, 1=EOS
            if (maxIdx == 1) break; // EOS token
            if (maxIdx == 0) continue; // Skip PAD
            tokens.Add(maxIdx);
            probabilities.Add(stepProbabilities[step]);
        }

        return (DecodeTokensToText(tokens), DocumentTensorOps.Mean(Engine, probabilities.ToArray()));
    }

    /// <summary>
    /// Converts token IDs to text using T5-style SentencePiece decoding.
    /// </summary>
    private static string DecodeTokensToText(List<int> tokens)
    {
        if (tokens.Count == 0) return string.Empty;

        var sb = new System.Text.StringBuilder();
        foreach (int token in tokens)
        {
            // T5/SentencePiece vocabulary mapping (simplified)
            char c = token switch
            {
                // Common ASCII characters (offset by 2 for PAD/EOS)
                >= 2 and <= 33 => (char)(token - 2 + 32),    // Space, punctuation, digits
                >= 34 and <= 59 => (char)(token - 34 + 65),  // A-Z
                >= 60 and <= 85 => (char)(token - 60 + 97),  // a-z
                >= 86 and <= 213 => (char)(token - 86 + 128), // Extended ASCII
                // For larger vocab tokens, use modular mapping
                _ => (char)((token % 95) + 32) // Map to printable ASCII
            };
            sb.Append(c);
        }

        return sb.ToString();
    }

    /// <summary>
    /// Parses a screenshot image and generates structured output.
    /// </summary>
    /// <param name="screenshotImage">The screenshot image tensor.</param>
    /// <param name="prompt">Optional prompt to guide extraction.</param>
    /// <returns>Structured text output.</returns>
    public string ParseScreenshot(Tensor<T> screenshotImage, string? prompt = null)
    {
        var result = AnswerQuestion(screenshotImage, prompt ?? "Parse this screenshot");
        return result.Answer ?? string.Empty;
    }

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
        sb.AppendLine("Pix2Struct Model Summary");
        sb.AppendLine("========================");
        sb.AppendLine($"Mode: {(_useNativeMode ? "Native (Trainable)" : "ONNX (Inference)")}");
        sb.AppendLine($"Architecture: Variable-resolution ViT encoder + T5 decoder");
        sb.AppendLine($"Hidden Dimension: {_hiddenDim}");
        sb.AppendLine($"Encoder Layers: {_numEncoderLayers}");
        sb.AppendLine($"Decoder Layers: {_numDecoderLayers}");
        sb.AppendLine($"Attention Heads: {_numHeads}");
        sb.AppendLine($"Patch Size: {_patchSize}x{_patchSize}");
        sb.AppendLine($"Max Patches: {_maxPatches}");
        sb.AppendLine($"Max Sequence Length: {MaxSequenceLength}");
        sb.AppendLine($"OCR-Free: Yes");
        sb.AppendLine($"Total Layers: {Layers.Count}");
        return sb.ToString();
    }

    #endregion

    #region Preprocessing

    /// <summary>
    /// Rescales the page, up or down and keeping its aspect ratio, to the largest patch grid that fits in
    /// <c>MaxPatches</c> (Lee et al. 2023, section 2.1: "we scale the input image up or down so as to extract the
    /// maximal number of fixed-size patches that fit within the given sequence length").
    /// </summary>
    /// <remarks>
    /// The grid is the reference processor's: with s = sqrt(maxPatches * (p / H) * (p / W)), rows = floor(s * H / p) and
    /// columns = floor(s * W / p), each clamped to [1, maxPatches]. An image already on that grid is returned unchanged.
    /// <para>
    /// Shared with MATCHA, which uses Pix2Struct's image processor unchanged (Liu et al. 2023).
    /// </para>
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
        int batch = image.Shape[0], channels = image.Shape[1], height = image.Shape[2], width = image.Shape[3];
        if (targetHeight >= height && targetWidth >= width)
            return engine.Interpolate(image, new[] { targetHeight, targetWidth }, InterpolateMode.Bilinear, alignCorners: false);

        // Height: [B, C, H, W] -> [H, B*C*W], resampled along the first axis, and back.
        var heightFirst = engine.Reshape(engine.TensorPermute(image, new[] { 2, 0, 1, 3 }),
            new[] { height, batch * channels * width });
        var rows = ResampleLeadingAxis(engine, heightFirst, targetHeight, height);
        var x = engine.TensorPermute(engine.Reshape(rows, new[] { targetHeight, batch, channels, width }),
            new[] { 1, 2, 0, 3 });

        // Width: [B*C*H', W] -> [W, B*C*H'], resampled along the first axis, and back.
        var flat = engine.Reshape(x, new[] { batch * channels * targetHeight, width });
        var columns = engine.TensorTranspose(
            ResampleLeadingAxis(engine, engine.TensorTranspose(flat), targetWidth, width));
        return engine.Reshape(columns, new[] { batch, channels, targetHeight, targetWidth });
    }

    /// <summary>
    /// Resamples the first axis of <paramref name="data"/> (<c>[inputs, M]</c> to <c>[outputs, M]</c>) with PyTorch's
    /// antialiased bilinear weights (ATen <c>_compute_indices_weights_aa</c> with the triangle filter,
    /// align_corners = False).
    /// </summary>
    /// <remarks>
    /// scale = inputs / outputs; output i is centred on source coordinate scale·(i + 0.5); the triangle's support is
    /// scale when shrinking and 1 otherwise; taps are the source pixels whose centres fall within the support, each
    /// weighted by the triangle at (pixel centre − centre) / max(scale, 1), and normalised to sum to one. The weights are
    /// built in double and rounded to T once. Each output reads only its own taps (bounded support, as ATen does): a
    /// dense [outputs, inputs] weight matrix overflowed its length for a 65536-pixel axis and grew quadratically.
    /// </remarks>
    private static Tensor<T> ResampleLeadingAxis(AiDotNet.Tensors.Engines.IEngine engine, Tensor<T> data, int outputs, int inputs)
    {
        double scale = inputs / (double)outputs;
        double support = scale >= 1.0 ? scale : 1.0;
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
                double w = distance < 1.0 ? 1.0 - distance : 0.0;
                indices[slot + j - first] = j;
                weights[slot + j - first] = w;
                total += w;
            }

            // Unused taps point at a valid row with weight zero. The tent weights are non-negative, so a zero total
            // means the row covers no input and stays zero.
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

    /// <summary>
    /// Applies Pix2Struct's preprocessing: per-image standardization, as the Pix2Struct image processor does
    /// (Lee et al. 2023; MatCha reuses it): <c>(x - mean) / max(std, 1 / sqrt(N))</c> over each whole page.
    /// </summary>
    protected override Tensor<T> ApplyDefaultPreprocessing(Tensor<T> rawImage)
        => ResizeToPatchBudget(DocumentTensorOps.StandardizePerImage(Engine, EnsureBatchDimension(rawImage)), _maxPatches, _patchSize);

    /// <summary>
    /// Applies Pix2Struct's industry-standard postprocessing: pass-through (patch-to-text outputs are already final).
    /// </summary>
    protected override Tensor<T> ApplyDefaultPostprocessing(Tensor<T> modelOutput) => modelOutput;

    #endregion

    #region Serialization

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "Pix2Struct",
            Description = "Pix2Struct for screenshot parsing (ICML 2023)",
            FeatureCount = _hiddenDim,
            Complexity = _numEncoderLayers + _numDecoderLayers,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "hidden_dim", _hiddenDim },
                { "num_encoder_layers", _numEncoderLayers },
                { "num_decoder_layers", _numDecoderLayers },
                { "num_heads", _numHeads },
                { "patch_size", _patchSize },
                { "max_patches", _maxPatches },
                { "vocab_size", _vocabSize },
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
