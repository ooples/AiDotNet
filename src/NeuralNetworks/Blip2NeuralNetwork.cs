using AiDotNet.Optimizers;
using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Onnx;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using Microsoft.ML.OnnxRuntime;
using AiDotNet.Validation;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// BLIP-2 (Bootstrapped Language-Image Pre-training 2) neural network for vision-language tasks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// BLIP-2 uses a Q-Former (Querying Transformer) to efficiently bridge frozen image encoders
/// with frozen large language models. The Q-Former uses learnable query tokens that interact
/// with frozen image features through cross-attention layers.
/// </para>
/// <para><b>For Beginners:</b> BLIP-2 is the next evolution of vision-language models!
///
/// Architecture overview:
/// 1. Frozen Image Encoder (ViT-G): Extracts image patch features
/// 2. Q-Former: Small trainable transformer that bridges vision and language
///    - Uses 32 learnable "query" tokens
///    - Queries attend to image features via cross-attention
///    - Output goes to the language model
/// 3. Frozen LLM (OPT/Flan-T5): Generates text from visual features
///
/// Why this architecture is brilliant:
/// - Only trains the small Q-Former (~188M parameters)
/// - Image encoder stays frozen (no GPU memory for gradients)
/// - LLM stays frozen (can use huge 66B+ models)
/// - Much cheaper to train than end-to-end models
///
/// Training stages:
/// 1. Vision-Language Representation Learning (Q-Former + ViT)
/// 2. Vision-to-Language Generative Learning (Q-Former + LLM)
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
/// var image = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 3, 224, 224 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new Blip2NeuralNetwork&lt;float&gt;(architecture))
///     .Build(trainX, trainY);
/// var output = result.Predict(image);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.Multimodal)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models", "https://arxiv.org/abs/2301.12597", Year = 2023, Authors = "Junnan Li, Dongxu Li, Silvio Savarese, Steven Hoi")]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.98, WeightDecay = 0.05,
                LearningRate = 1e-4, MinLearningRate = 5e-5, WarmupSteps = 2000,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Li et al. 2023, Sec. 3.4: AdamW with beta1 0.9, beta2 0.98 and weight decay 0.05; a cosine learning rate decay with a peak of 1e-4, a linear warmup of 2k steps, and a minimum rate of 5e-5 at the second stage.")]
public partial class Blip2NeuralNetwork<T> : MultimodalModelLayoutBase<T>, IBlip2Model<T>
{
    private readonly Blip2Options _options;

    #region Execution Mode

    /// <summary>
    /// Indicates whether this BLIP-2 network uses native layers (true) or ONNX models (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    #region ONNX Mode Fields

    /// <summary>
    /// The ONNX inference session for the vision encoder.
    /// </summary>
    private readonly InferenceSession? _visionEncoder;

    /// <summary>
    /// The ONNX inference session for the Q-Former.
    /// </summary>
    private readonly InferenceSession? _qformer;

    /// <summary>
    /// The ONNX inference session for the language model.
    /// </summary>
    private readonly InferenceSession? _languageModel;

    /// <summary>
    /// Path to the vision encoder ONNX model file.
    /// </summary>
    private readonly string? _visionEncoderPath;

    /// <summary>
    /// Path to the Q-Former ONNX model file.
    /// </summary>
    private readonly string? _qformerPath;

    /// <summary>
    /// Path to the language model ONNX model file.
    /// </summary>
    private readonly string? _languageModelPath;

    private readonly string _visionOutputName = string.Empty;
    private readonly string _queryOutputName = string.Empty;
    private readonly bool _onnxSupportsImageQueries;
    private readonly bool _onnxSupportsTextQueries;

    #endregion

    #region Native Mode Fields

    /// <summary>
    /// Vision transformer layers for image encoding (native mode).
    /// </summary>
    private readonly List<ILayer<T>> _visionEncoderLayers = [];

    /// <summary>
    /// Q-Former self-attention layers (native mode).
    /// </summary>
    private readonly List<ILayer<T>> _qformerSelfAttentionLayers = [];

    /// <summary>
    /// Q-Former cross-attention layers (native mode).
    /// </summary>
    private readonly List<ILayer<T>> _qformerCrossAttentionLayers = [];

    /// <summary>
    /// Q-Former feed-forward layers (native mode).
    /// </summary>
    private readonly List<ILayer<T>> _qformerFeedForwardLayers = [];

    /// <summary>
    /// Language model projection layer (native mode).
    /// </summary>
    private ILayer<T>? _languageModelProjection;

    /// <summary>
    /// Language model decoder layers for text generation (native mode).
    /// </summary>
    private readonly List<TransformerDecoderLayer<T>> _lmDecoderLayers = [];

    /// <summary>
    /// Language model head for projecting decoder output to vocabulary logits.
    /// </summary>
    private ILayer<T>? _lmHead;

    /// <summary>
    /// Number of LM decoder layers.
    /// </summary>
    private readonly int _numLmDecoderLayers;

    /// <summary>
    /// Gradient storage for query tokens.
    /// </summary>
    [Scratch]
    private Tensor<T>? _queryTokensGradients;

    /// <summary>
    /// Gradient storage for positional embeddings.
    /// </summary>
    [Scratch]
    private Tensor<T>? _queryPositionalEmbeddingsGradients;

    /// <summary>
    /// Learnable query tokens for Q-Former.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _queryTokens;

    /// <summary>
    /// Vision CLS token.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _visionClsToken;

    /// <summary>
    /// Vision positional embeddings.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _visionPositionalEmbeddings;

    /// <summary>
    /// Query positional embeddings.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _queryPositionalEmbeddings;

    /// <summary>
    /// Text token embeddings for Q-Former text encoder.
    /// </summary>
    private ILayer<T>? _textTokenEmbedding;

    /// <summary>
    /// Patch embedding layer for vision.
    /// </summary>
    private ILayer<T>? _patchEmbedding;

    /// <summary>
    /// Image-text matching head.
    /// </summary>
    private ILayer<T>? _itmHead;

    /// <summary>
    /// Image-text contrastive projection.
    /// </summary>
    private ILayer<T>? _itcProjection;

    #endregion

    #region Shared Fields

    /// <summary>
    /// The tokenizer for processing text input.
    /// </summary>
    private readonly ITokenizer _tokenizer;

    /// <summary>
    /// Optimizer for training.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// Loss function for training.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;

    /// <summary>
    /// The dimensionality of the shared embedding space.
    /// </summary>
    private readonly int _embeddingDimension;

    /// <summary>
    /// Maximum sequence length for text encoder.
    /// </summary>
    private readonly int _maxSequenceLength;

    /// <summary>
    /// Expected image size (width and height).
    /// </summary>
    private readonly int _imageSize;

    /// <summary>
    /// Hidden dimension for Q-Former.
    /// </summary>
    private readonly int _qformerHiddenDim;

    /// <summary>
    /// Number of Q-Former layers.
    /// </summary>
    private readonly int _numQformerLayers;

    /// <summary>
    /// Number of attention heads in Q-Former.
    /// </summary>
    private readonly int _numHeads;

    /// <summary>
    /// Number of learnable query tokens.
    /// </summary>
    private readonly int _numQueryTokens;

    /// <summary>
    /// Patch size for vision transformer.
    /// </summary>
    private readonly int _patchSize;

    /// <summary>
    /// Vocabulary size for text encoder.
    /// </summary>
    private readonly int _vocabularySize;

    /// <summary>
    /// Vision encoder hidden dimension.
    /// </summary>
    private readonly int _visionHiddenDim;

    /// <summary>
    /// Language model hidden dimension.
    /// </summary>
    private readonly int _lmHiddenDim;

    /// <summary>
    /// Type of language model backbone.
    /// </summary>
    private readonly LanguageModelBackbone _languageModelBackbone;

    #endregion

    #region IMultimodalEmbedding Properties

    /// <inheritdoc/>
    public int EmbeddingDimension => _embeddingDimension;

    /// <inheritdoc/>
    public int MaxSequenceLength => _maxSequenceLength;

    /// <inheritdoc/>
    public int ImageSize => _imageSize;

    #endregion

    #region IBlip2Model Properties

    /// <summary>Gets the configured visual-query count, validated against an image-query export.</summary>
    /// <exception cref="NotSupportedException">The ONNX export only supports text queries.</exception>
    public int NumQueryTokens => !_useNativeMode && !_onnxSupportsImageQueries
        ? throw new NotSupportedException("The ONNX Q-Former export has no visual-query operation or query-token count.")
        : _numQueryTokens;

    /// <inheritdoc/>
    public LanguageModelBackbone LanguageModelBackbone => _languageModelBackbone;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a BLIP-2 network using pretrained ONNX models.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="visionEncoderPath">Path to the vision encoder ONNX model.</param>
    /// <param name="qformerPath">Path to the Q-Former ONNX model.</param>
    /// <param name="languageModelPath">Path to the language model ONNX model.</param>
    /// <param name="languageModelBackbone">Type of LLM backbone (default: OPT).</param>
    /// <param name="embeddingDimension">Dimension of the shared embedding space.</param>
    /// <param name="maxSequenceLength">Maximum text sequence length.</param>
    /// <param name="imageSize">Expected image size.</param>
    /// <param name="tokenizer">Tokenizer for text processing. REQUIRED - must match the language model backbone.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// When loading pretrained ONNX models, you MUST provide a tokenizer that matches
    /// the language model backbone. Use <see cref="Tokenization.HuggingFace.AutoTokenizer"/>
    /// to load the correct tokenizer, or use <see cref="Tokenization.LanguageModelTokenizerFactory.GetHuggingFaceModelName"/>
    /// to get the model name for your backbone.
    /// </para>
    /// <para>VisionDim and EmbeddingDimension describe observable graph output widths,
    /// not inferred native layer widths. The Q-Former export must already produce shared
    /// embedding features: this wrapper does not load a separate ONNX projection head.
    /// An export may support image queries, text queries, or both through defaulted inputs.
    /// Native-only architecture overrides are rejected. These embedding contracts do not
    /// establish compatibility or quality of a separate language-generation export.</para>
    /// </remarks>
    public Blip2NeuralNetwork(
        NeuralNetworkArchitecture<T> architecture,
        string visionEncoderPath,
        string qformerPath,
        string languageModelPath,
        ITokenizer tokenizer,
        Blip2Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture,
               lossFunction ?? new ContrastiveLoss<T>(),
               1.0)
    {
        _options = options ?? new Blip2Options();
        _options.ValidateOnnx();
        Options = _options;

        // Validate ONNX model paths
        if (string.IsNullOrWhiteSpace(visionEncoderPath))
            throw new ArgumentException("Vision encoder path cannot be null or empty.", nameof(visionEncoderPath));
        if (string.IsNullOrWhiteSpace(qformerPath))
            throw new ArgumentException("Q-Former path cannot be null or empty.", nameof(qformerPath));
        if (string.IsNullOrWhiteSpace(languageModelPath))
            throw new ArgumentException("Language model path cannot be null or empty.", nameof(languageModelPath));
        if (!File.Exists(visionEncoderPath))
            throw new FileNotFoundException($"Vision encoder model not found: {visionEncoderPath}");
        if (!File.Exists(qformerPath))
            throw new FileNotFoundException($"Q-Former model not found: {qformerPath}");
        if (!File.Exists(languageModelPath))
            throw new FileNotFoundException($"Language model not found: {languageModelPath}");

        _useNativeMode = false;
        _visionEncoderPath = visionEncoderPath;
        _qformerPath = qformerPath;
        _languageModelPath = languageModelPath;
        _languageModelBackbone = _options.LanguageModelBackbone;
        _embeddingDimension = _options.EmbeddingDimension;
        _maxSequenceLength = _options.MaxSequenceLength;
        _imageSize = _options.ImageSize;
        _qformerHiddenDim = _options.QformerHiddenDim;
        _numQformerLayers = _options.NumQformerLayers;
        _numHeads = _options.NumHeads;
        _numQueryTokens = _options.NumQueryTokens;
        _patchSize = _options.PatchSize;
        _vocabularySize = _options.VocabSize;
        _visionHiddenDim = _options.VisionDim;
        _lmHiddenDim = _options.LmHiddenDim;
        _numLmDecoderLayers = _options.NumLmDecoderLayers;

        Guard.NotNull(tokenizer);
        _tokenizer = tokenizer;

        InferenceSession? visionEncoder = null;
        InferenceSession? qformer = null;
        InferenceSession? languageModel = null;

        try
        {
            visionEncoder = new InferenceSession(visionEncoderPath);
            qformer = new InferenceSession(qformerPath);
            languageModel = new InferenceSession(languageModelPath);

            var visionGraph = new OnnxGraphSignature(OnnxModelRole.ImageEncoder, visionEncoder);
            var queryGraph = new OnnxGraphSignature(OnnxModelRole.QueryTransformer, qformer);
            // The generation export/projection contract is separate from these embedding
            // operations. Publishing its signature does not infer native language-model depth.
            var languageGraph = new OnnxGraphSignature(OnnxModelRole.LanguageModel, languageModel);
            visionGraph.RequireInputSet("pixel_values");
            visionGraph.RequireInput("pixel_values", OnnxTensors.TensorElementType.Float, 1, 3, _imageSize, _imageSize);
            _visionOutputName = visionGraph.RequireEmbeddingOutput(_visionHiddenDim, OnnxEmbeddingLayouts.TokenFeatures);

            _onnxSupportsImageQueries = queryGraph.CanSupplyInputSet("encoder_hidden_states");
            _onnxSupportsTextQueries = queryGraph.CanSupplyInputSet("input_ids", "attention_mask");
            if (!_onnxSupportsImageQueries && !_onnxSupportsTextQueries)
                throw new ArgumentException("ONNX Q-Former requires inputs that neither the image nor the text operation can supply.", nameof(options));
            if (_onnxSupportsImageQueries)
            {
                var visionShape = visionGraph.Outputs[_visionOutputName].Dimensions;
                queryGraph.RequireInputAxes("encoder_hidden_states", OnnxTensors.TensorElementType.Float,
                    1, visionShape[1], _visionHiddenDim);
            }
            else if (_numQueryTokens != new Blip2Options().NumQueryTokens)
            {
                throw new ArgumentException("ONNX text-only Q-Former cannot honor NumQueryTokens; it has no visual-query operation.", nameof(options));
            }
            if (_onnxSupportsTextQueries)
            {
                queryGraph.RequireInput("input_ids", OnnxTensors.TensorElementType.Int64, 1, _maxSequenceLength);
                queryGraph.RequireInput("attention_mask", OnnxTensors.TensorElementType.Int64, 1, _maxSequenceLength);
            }
            var layouts = _onnxSupportsImageQueries ? OnnxEmbeddingLayouts.TokenFeatures
                : OnnxEmbeddingLayouts.TokenFeatures | OnnxEmbeddingLayouts.BatchedVector;
            _queryOutputName = queryGraph.RequireEmbeddingOutput(_embeddingDimension, layouts);
            if (_onnxSupportsImageQueries && queryGraph.Outputs[_queryOutputName].Dimensions[1] is int actualQueries
                && actualQueries != _numQueryTokens)
                throw new ArgumentException($"ONNX Q-Former produces {actualQueries} visual queries, conflicting with NumQueryTokens {_numQueryTokens}.", nameof(options));
            OnnxConfiguration = new OnnxMultimodalConfiguration(_embeddingDimension, _maxSequenceLength,
                _imageSize, _tokenizer.VocabularySize, null, 3, visionGraph, queryGraph, languageGraph);

            _visionEncoder = visionEncoder;
            _qformer = qformer;
            _languageModel = languageModel;

            _optimizer = optimizer
                ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
                ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
            _lossFunction = lossFunction ?? new ContrastiveLoss<T>();

            InitializeLayers();
        }
        catch
        {
            // Attempt every release while preserving the original construction error.
            try { languageModel?.Dispose(); }
            catch (Exception disposeError)
            {
                System.Diagnostics.Trace.TraceWarning(
                    "BLIP-2 construction failed and releasing its languageModel also failed " +
                    $"({disposeError.GetType().Name}: {disposeError.Message}).");
            }
            try { qformer?.Dispose(); }
            catch (Exception disposeError)
            {
                System.Diagnostics.Trace.TraceWarning(
                    "BLIP-2 construction failed and releasing its qformer also failed " +
                    $"({disposeError.GetType().Name}: {disposeError.Message}).");
            }
            try { visionEncoder?.Dispose(); }
            catch (Exception disposeError)
            {
                System.Diagnostics.Trace.TraceWarning(
                    "BLIP-2 construction failed and releasing its visionEncoder also failed " +
                    $"({disposeError.GetType().Name}: {disposeError.Message}).");
            }

            throw;
        }
    }

    /// <summary>
    /// Creates a BLIP-2 network using native library layers.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="imageSize">Expected image size (default 224 for BLIP-2).</param>
    /// <param name="channels">Number of image channels (default 3 for RGB).</param>
    /// <param name="patchSize">Patch size for vision transformer.</param>
    /// <param name="vocabularySize">Text vocabulary size (BERT: 30522).</param>
    /// <param name="maxSequenceLength">Maximum text sequence length.</param>
    /// <param name="embeddingDimension">Dimension of shared embedding space.</param>
    /// <param name="qformerHiddenDim">Q-Former hidden dimension.</param>
    /// <param name="visionHiddenDim">Vision encoder hidden dimension.</param>
    /// <param name="lmHiddenDim">Language model hidden dimension.</param>
    /// <param name="numQformerLayers">Number of Q-Former layers.</param>
    /// <param name="numQueryTokens">Number of learnable query tokens.</param>
    /// <param name="numHeads">Number of attention heads.</param>
    /// <param name="numLmDecoderLayers">Number of language model decoder layers for text generation.</param>
    /// <param name="languageModelBackbone">Type of LLM backbone (default: OPT).</param>
    /// <param name="tokenizer">Optional tokenizer for text processing. If null, creates a default based on backbone.</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// For training from scratch, the tokenizer defaults to a basic implementation
    /// matching the language model backbone's special tokens. For production use,
    /// load a pretrained tokenizer using <see cref="Tokenization.HuggingFace.AutoTokenizer"/>.
    /// </para>
    /// </remarks>
    public Blip2NeuralNetwork(
        NeuralNetworkArchitecture<T> architecture,
        Blip2Options? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture,
               lossFunction ?? new ContrastiveLoss<T>(),
               1.0)
    {
        _options = options ?? new Blip2Options();
        _options.Validate();

        Options = _options;

        _useNativeMode = true;
        _embeddingDimension = _options.EmbeddingDimension;
        _maxSequenceLength = _options.MaxSequenceLength;
        _imageSize = _options.ImageSize;
        _qformerHiddenDim = _options.QformerHiddenDim;
        _visionHiddenDim = _options.VisionDim;
        _lmHiddenDim = _options.LmHiddenDim;
        _numQformerLayers = _options.NumQformerLayers;
        _numHeads = _options.NumHeads;
        _numQueryTokens = _options.NumQueryTokens;
        _patchSize = _options.PatchSize;
        _vocabularySize = _options.VocabSize;
        _numLmDecoderLayers = _options.NumLmDecoderLayers;
        _languageModelBackbone = _options.LanguageModelBackbone;

        // Use factory to create appropriate tokenizer for the backbone, or use provided tokenizer
        _tokenizer = tokenizer ?? Tokenization.LanguageModelTokenizerFactory.CreateForBackbone(_options.LanguageModelBackbone);
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        _lossFunction = lossFunction ?? new ContrastiveLoss<T>();

        InitializeNativeLayers(_options.Channels);
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes layers for both modes.
    /// </summary>
    protected override void InitializeLayers()
    {
        // Register any layers as needed
    }

    /// <summary>
    /// Initializes native mode layers.
    /// </summary>
    private void InitializeNativeLayers(int channels)
    {
        int numPatches = (_imageSize / _patchSize) * (_imageSize / _patchSize);

        Layers.Clear();

        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateBlip2Layers(
                _imageSize, channels, _patchSize, _visionHiddenDim,
                _qformerHiddenDim, _numQformerLayers, _numHeads, _vocabularySize,
                _embeddingDimension, _lmHiddenDim, _numLmDecoderLayers, _maxSequenceLength));
        }

        // Distribute layers to internal fields
        int idx = 0;

        // Vision encoder: PatchEmbed
        _patchEmbedding = Layers[idx++];

        // Q-Former layers: (self-attn + cross-attn + FFN) × numQformerLayers
        _qformerSelfAttentionLayers.Clear();
        _qformerCrossAttentionLayers.Clear();
        _qformerFeedForwardLayers.Clear();
        for (int i = 0; i < _numQformerLayers; i++)
        {
            _qformerSelfAttentionLayers.Add(Layers[idx++]);
            _qformerCrossAttentionLayers.Add(Layers[idx++]);
            _qformerFeedForwardLayers.Add((DenseLayer<T>)Layers[idx++]);
        }

        // Text embedding
        _textTokenEmbedding = Layers[idx++];

        // ITM head + ITC projection + LM projection
        _itmHead = Layers[idx++];
        _itcProjection = Layers[idx++];
        _languageModelProjection = Layers[idx++];

        // LM decoder layers
        _lmDecoderLayers.Clear();
        for (int i = 0; i < _numLmDecoderLayers; i++)
            _lmDecoderLayers.Add((TransformerDecoderLayer<T>)Layers[idx++]);

        // LM head
        _lmHead = Layers[idx++];

        // Vision CLS token and positional embeddings
        _visionClsToken = Tensor<T>.CreateDefault([1, _visionHiddenDim], NumOps.Zero);
        _visionPositionalEmbeddings = Tensor<T>.CreateDefault([numPatches + 1, _visionHiddenDim], NumOps.Zero);

        // Learnable query tokens
        _queryTokens = Tensor<T>.CreateDefault([_numQueryTokens, _qformerHiddenDim], NumOps.Zero);
        _queryPositionalEmbeddings = Tensor<T>.CreateDefault([_numQueryTokens, _qformerHiddenDim], NumOps.Zero);

        // Gradient storage for query tokens and positional embeddings
        _queryTokensGradients = Tensor<T>.CreateDefault([_numQueryTokens, _qformerHiddenDim], NumOps.Zero);
        _queryPositionalEmbeddingsGradients = Tensor<T>.CreateDefault([_numQueryTokens, _qformerHiddenDim], NumOps.Zero);

        // Initialize with small random values
        InitializeWeights();
    }

    /// <summary>
    /// Initializes weights with appropriate random values.
    /// </summary>
    private void InitializeWeights()
    {
        var random = RandomHelper.CreateSeededRandom(42);
        double scale = 0.02;

        // Initialize query tokens
        if (_queryTokens is not null)
        {
            for (int i = 0; i < _queryTokens.Shape[0]; i++)
            {
                for (int j = 0; j < _queryTokens.Shape[1]; j++)
                {
                    _queryTokens[i, j] = NumOps.FromDouble(random.NextDouble() * scale - scale / 2);
                }
            }
        }

        // Initialize CLS token
        if (_visionClsToken is not null)
        {
            for (int j = 0; j < _visionClsToken.Shape[1]; j++)
            {
                _visionClsToken[0, j] = NumOps.FromDouble(random.NextDouble() * scale - scale / 2);
            }
        }

        // Initialize positional embeddings
        if (_visionPositionalEmbeddings is not null)
        {
            for (int i = 0; i < _visionPositionalEmbeddings.Shape[0]; i++)
            {
                for (int j = 0; j < _visionPositionalEmbeddings.Shape[1]; j++)
                {
                    _visionPositionalEmbeddings[i, j] = NumOps.FromDouble(random.NextDouble() * scale - scale / 2);
                }
            }
        }

        if (_queryPositionalEmbeddings is not null)
        {
            for (int i = 0; i < _queryPositionalEmbeddings.Shape[0]; i++)
            {
                for (int j = 0; j < _queryPositionalEmbeddings.Shape[1]; j++)
                {
                    _queryPositionalEmbeddings[i, j] = NumOps.FromDouble(random.NextDouble() * scale - scale / 2);
                }
            }
        }
    }

    #endregion

    #region IMultimodalEmbedding Implementation

    /// <inheritdoc/>
    public Vector<T> GetTextEmbedding(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty.", nameof(text));

        if (_useNativeMode)
        {
            return GetTextEmbeddingNative(text);
        }
        else
        {
            return GetTextEmbeddingOnnx(text);
        }
    }

    /// <inheritdoc/>
    public IEnumerable<Vector<T>> GetTextEmbeddings(IEnumerable<string> texts)
    {
        if (texts is null)
            throw new ArgumentNullException(nameof(texts));

        foreach (var text in texts)
        {
            yield return GetTextEmbedding(text);
        }
    }

    /// <inheritdoc/>
    public Vector<T> GetImageEmbedding(Tensor<T> image)
    {
        if (image is null)
            throw new ArgumentNullException(nameof(image));

        ValidateImageShape(image);

        // Extract Q-Former features and return the mean
        var qformerOutput = ExtractQFormerFeatures(image);

        // Average over query dimension
        var embedding = QueryMean(qformerOutput, _numQueryTokens, _embeddingDimension, _embeddingDimension);

        return VectorHelper.Normalize(embedding);
    }

    /// <inheritdoc/>
    public IEnumerable<Vector<T>> GetImageEmbeddings(IEnumerable<Tensor<T>> images)
    {
        if (images is null)
            throw new ArgumentNullException(nameof(images));

        foreach (var image in images)
        {
            yield return GetImageEmbedding(image);
        }
    }

    /// <inheritdoc/>
    public T ComputeSimilarity(Vector<T> textEmbedding, Vector<T> imageEmbedding)
    {
        if (textEmbedding is null)
            throw new ArgumentNullException(nameof(textEmbedding));
        if (imageEmbedding is null)
            throw new ArgumentNullException(nameof(imageEmbedding));
        if (textEmbedding.Length != imageEmbedding.Length)
            throw new ArgumentException("Embedding vectors must have the same dimension.");

        return Engine.DotProduct(textEmbedding, imageEmbedding);
    }

    #endregion

    #region IBlip2Model Implementation

    /// <inheritdoc/>
    public Tensor<T> ExtractQFormerFeatures(Tensor<T> image)
    {
        if (image is null)
            throw new ArgumentNullException(nameof(image));

        ValidateImageShape(image);

        if (_useNativeMode)
        {
            return ExtractQFormerFeaturesNative(image);
        }
        else
        {
            return ExtractQFormerFeaturesOnnx(image);
        }
    }

    /// <inheritdoc/>
    public string GenerateCaption(
        Tensor<T> image,
        string? prompt = null,
        int maxLength = 30,
        int numBeams = 5,
        double temperature = 1.0)
    {
        if (image is null)
            throw new ArgumentNullException(nameof(image));

        ValidateImageShape(image);

        // Extract Q-Former features
        var qformerFeatures = ExtractQFormerFeatures(image);

        // Project to LLM space
        var projectedFeatures = ProjectToLmSpace(qformerFeatures);

        // Generate using LLM
        return GenerateWithLm(projectedFeatures, prompt, maxLength, numBeams, temperature);
    }

    /// <inheritdoc/>
    public IEnumerable<(string Caption, T Score)> GenerateCaptions(
        Tensor<T> image,
        int numCaptions = 5,
        string? prompt = null,
        int maxLength = 30,
        double temperature = 0.9,
        double topP = 0.95)
    {
        if (image is null)
            throw new ArgumentNullException(nameof(image));

        ValidateImageShape(image);

        var captions = new List<(string Caption, T Score)>();

        // Extract Q-Former features once
        var qformerFeatures = ExtractQFormerFeatures(image);
        var projectedFeatures = ProjectToLmSpace(qformerFeatures);

        // Generate multiple captions with sampling
        for (int i = 0; i < numCaptions; i++)
        {
            var caption = GenerateWithLm(projectedFeatures, prompt, maxLength, 1, temperature);
            var score = ScoreCaption(qformerFeatures, caption);
            captions.Add((caption, score));
        }

        // Sort by score descending
        return captions.OrderByDescending(c => NumOps.ToDouble(c.Score));
    }

    /// <inheritdoc/>
    public string AnswerQuestion(Tensor<T> image, string question, int maxLength = 30)
    {
        if (image is null)
            throw new ArgumentNullException(nameof(image));
        if (string.IsNullOrWhiteSpace(question))
            throw new ArgumentException("Question cannot be null or empty.", nameof(question));

        ValidateImageShape(image);

        // Format question as prompt - Flan-T5 uses "Answer:" style, OPT uses "Short answer:"
        string prompt = _languageModelBackbone == LanguageModelBackbone.FlanT5
            ? $"Question: {question} Answer:"
            : $"Question: {question} Short answer:";

        return GenerateCaption(image, prompt, maxLength, numBeams: 3, temperature: 0.7);
    }

    /// <inheritdoc/>
    public T ComputeImageTextMatch(Tensor<T> image, string text)
    {
        if (image is null)
            throw new ArgumentNullException(nameof(image));
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty.", nameof(text));

        ValidateImageShape(image);

        if (_useNativeMode)
        {
            return ComputeItmNative(image, text);
        }
        else
        {
            return ComputeItmOnnx(image, text);
        }
    }

    /// <inheritdoc/>
    public T ComputeContrastiveSimilarity(Tensor<T> image, string text)
    {
        var imageEmbedding = GetImageEmbedding(image);
        var textEmbedding = GetTextEmbedding(text);
        return ComputeSimilarity(textEmbedding, imageEmbedding);
    }

    /// <inheritdoc/>
    public Vector<T> GroundText(Tensor<T> image, string description)
    {
        if (image is null)
            throw new ArgumentNullException(nameof(image));
        if (string.IsNullOrWhiteSpace(description))
            throw new ArgumentException("Description cannot be null or empty.", nameof(description));

        ValidateImageShape(image);

        // Get attention weights from Q-Former cross-attention
        var attentionWeights = GetCrossAttentionWeights(image, description);

        // Convert attention to bounding box
        return AttentionToBoundingBox(attentionWeights);
    }

    /// <inheritdoc/>
    public string GenerateWithInstruction(Tensor<T> image, string instruction, int maxLength = 100)
    {
        if (image is null)
            throw new ArgumentNullException(nameof(image));
        if (string.IsNullOrWhiteSpace(instruction))
            throw new ArgumentException("Instruction cannot be null or empty.", nameof(instruction));

        ValidateImageShape(image);

        return GenerateCaption(image, instruction, maxLength, numBeams: 5, temperature: 0.7);
    }

    /// <inheritdoc/>
    public Dictionary<string, T> ZeroShotClassify(Tensor<T> image, IEnumerable<string> classLabels)
    {
        return ZeroShotClassify(image, classLabels, useItm: false);
    }

    /// <summary>
    /// Performs zero-shot image classification with optional ITM scoring.
    /// </summary>
    public Dictionary<string, T> ZeroShotClassify(
        Tensor<T> image,
        IEnumerable<string> classLabels,
        bool useItm)
    {
        if (image is null)
            throw new ArgumentNullException(nameof(image));
        if (classLabels is null)
            throw new ArgumentNullException(nameof(classLabels));

        var labels = classLabels.ToList();
        if (labels.Count == 0)
            throw new ArgumentException("At least one class label is required.", nameof(classLabels));

        ValidateImageShape(image);

        var scores = new Dictionary<string, T>();

        if (useItm)
        {
            // Use ITM for more accurate but slower classification
            foreach (var label in labels)
            {
                var prompt = $"a photo of {label}";
                scores[label] = ComputeImageTextMatch(image, prompt);
            }
        }
        else
        {
            // Use ITC for faster classification
            var imageEmbedding = GetImageEmbedding(image);
            foreach (var label in labels)
            {
                var prompt = $"a photo of {label}";
                var textEmbedding = GetTextEmbedding(prompt);
                scores[label] = ComputeSimilarity(textEmbedding, imageEmbedding);
            }
        }

        // Softmax normalization
        return SoftmaxScores(scores);
    }

    /// <inheritdoc/>
    public IEnumerable<(int Index, T Score)> RetrieveImages(
        string query,
        IEnumerable<Tensor<T>> imageFeatures,
        int topK = 10,
        bool useItmReranking = true,
        int rerankTopN = 100)
    {
        if (string.IsNullOrWhiteSpace(query))
            throw new ArgumentException("Query cannot be null or empty.", nameof(query));
        if (imageFeatures is null)
            throw new ArgumentNullException(nameof(imageFeatures));

        var featuresList = imageFeatures.ToList();
        if (featuresList.Count == 0)
            return Enumerable.Empty<(int, T)>();

        var textEmbedding = GetTextEmbedding(query);

        // Stage 1: ITC-based retrieval
        var candidates = new List<(int Index, T Score)>();
        for (int i = 0; i < featuresList.Count; i++)
        {
            // Get image embedding from Q-Former features
            var qformerOutput = featuresList[i];
            var embedding = QueryMean(
                qformerOutput, Math.Min(_numQueryTokens, qformerOutput.Shape[0]), _embeddingDimension, _embeddingDimension);
            embedding = VectorHelper.Normalize(embedding);

            var score = ComputeSimilarity(textEmbedding, embedding);
            candidates.Add((i, score));
        }

        // Sort by score
        candidates = candidates.OrderByDescending(c => NumOps.ToDouble(c.Score)).ToList();

        if (!useItmReranking)
        {
            return candidates.Take(topK);
        }

        // Stage 2: ITM reranking of top candidates
        // Note: This would require the original images, not just features
        // For now, return ITC results
        return candidates.Take(topK);
    }

    #endregion

    #region Native Mode Implementation

    /// <summary>
    /// Gets text embedding using native layers.
    /// </summary>
    private Vector<T> GetTextEmbeddingNative(string text)
    {
        // Bounded like the ONNX path (and BLIP-2's max_txt_len): the Q-Former text path self-attends over every
        // token, so an unbounded input would allocate seq^2 attention scores per head.
        var encoded = _tokenizer.Encode(text, new EncodingOptions
        {
            MaxLength = _maxSequenceLength, Truncation = true, AddSpecialTokens = true
        });
        var inputIds = encoded.TokenIds;

        if (_textTokenEmbedding is null)
            throw new InvalidOperationException("Text token embedding not initialized.");

        // Create input tensor
        var inputTensor = Tensor<T>.CreateDefault([inputIds.Count], NumOps.Zero);
        for (int i = 0; i < inputIds.Count; i++)
        {
            inputTensor[i] = NumOps.FromDouble(inputIds[i]);
        }

        // BLIP-2 image-text contrastive text feature (Li et al. 2023, §3.2): the tokens run through the
        // Q-Former's text path -- the same self-attention and feed-forward blocks the queries use, without
        // the cross-attention to the image -- and the [CLS] (first) token's output is the text feature.
        var hidden = _textTokenEmbedding.Forward(inputTensor);
        for (int layer = 0; layer < _numQformerLayers; layer++)
        {
            if (layer < _qformerSelfAttentionLayers.Count)
                hidden = _qformerSelfAttentionLayers[layer].Forward(hidden);
            if (layer < _qformerFeedForwardLayers.Count)
                hidden = _qformerFeedForwardLayers[layer].Forward(hidden);
        }

        var clsEmbedding = new Vector<T>(_qformerHiddenDim);
        int width = Math.Min(_qformerHiddenDim, hidden.Shape[hidden.Shape.Length - 1]);
        Engine.Reshape(Engine.TensorSlice(hidden, new[] { 0, 0 }, new[] { 1, width }), new[] { width })
            .CopyTo(clsEmbedding.AsWritableSpan().Slice(0, width));

        // Project to embedding dimension
        if (_itcProjection is not null)
        {
            var projInput = Tensor<T>.FromVector(clsEmbedding);
            var projected = _itcProjection.Forward(projInput);
            var result = new Vector<T>(_embeddingDimension);
            for (int i = 0; i < _embeddingDimension; i++)
            {
                result[i] = projected[i];
            }
            return VectorHelper.Normalize(result);
        }

        return VectorHelper.Normalize(clsEmbedding);
    }

    /// <summary>
    /// Extracts Q-Former features using native layers.
    /// </summary>
    private Tensor<T> ExtractQFormerFeaturesNative(Tensor<T> image)
    {
        // Step 1: Vision encoder
        if (_patchEmbedding is null || _visionClsToken is null || _visionPositionalEmbeddings is null)
            throw new InvalidOperationException("Vision encoder not initialized.");

        var patches = _patchEmbedding.Forward(image);
        int numPatches = patches.Shape[0];

        // Prepend the CLS token and add the positional embeddings with engine operations, so the tape reaches the
        // CLS token, the positional embeddings and the patch embedding. Host element copies cut them off: the
        // previous training step could only apply stale accumulated gradients.
        var clsRow = Engine.TensorSlice(_visionClsToken, new[] { 0, 0 }, new[] { 1, _visionHiddenDim });
        var patchRows = Engine.Reshape(patches, new[] { numPatches, _visionHiddenDim });
        var withCls = Engine.TensorConcatenate(new[] { clsRow, patchRows }, axis: 0);

        int posLen = Math.Min(withCls.Shape[0], _visionPositionalEmbeddings.Shape[0]);
        var positional = Engine.TensorSlice(_visionPositionalEmbeddings, new[] { 0, 0 }, new[] { posLen, _visionHiddenDim });
        if (posLen < withCls.Shape[0])
        {
            positional = Engine.TensorConcatenate(new[]
            {
                positional,
                new Tensor<T>(new[] { withCls.Shape[0] - posLen, _visionHiddenDim }),
            }, axis: 0);
        }

        var visionOutput = Engine.TensorAdd(withCls, positional);

        // Step 2: Q-Former
        if (_queryTokens is null || _queryPositionalEmbeddings is null)
            throw new InvalidOperationException("Q-Former not initialized.");

        // The learned queries plus their positional embeddings (Li et al. 2023), recorded on the tape.
        var queryEmbeddings = Engine.TensorAdd(
            Engine.TensorSlice(_queryTokens, new[] { 0, 0 }, new[] { _numQueryTokens, _qformerHiddenDim }),
            Engine.TensorSlice(_queryPositionalEmbeddings, new[] { 0, 0 }, new[] { _numQueryTokens, _qformerHiddenDim }));

        // Process through Q-Former layers
        for (int layer = 0; layer < _numQformerLayers; layer++)
        {
            // Self-attention among queries
            if (layer < _qformerSelfAttentionLayers.Count)
            {
                queryEmbeddings = _qformerSelfAttentionLayers[layer].Forward(queryEmbeddings);
            }

            // Cross-attention to vision features
            if (layer < _qformerCrossAttentionLayers.Count)
            {
                // Need to project vision features to Q-Former dimension
                var projectedVision = ProjectVisionToQformer(visionOutput);
                queryEmbeddings = ApplyCrossAttention(
                    _qformerCrossAttentionLayers[layer],
                    queryEmbeddings,
                    projectedVision);
            }

            // Feed-forward
            if (layer < _qformerFeedForwardLayers.Count)
            {
                queryEmbeddings = _qformerFeedForwardLayers[layer].Forward(queryEmbeddings);
            }
        }

        // Project to embedding dimension
        if (_itcProjection is not null)
        {
            // Every query row through the projection at once: the dense layer maps the last axis.
            return Engine.Reshape(
                _itcProjection.Forward(Engine.Reshape(queryEmbeddings, new[] { _numQueryTokens, _qformerHiddenDim })),
                new[] { _numQueryTokens, _embeddingDimension });
        }

        return queryEmbeddings;
    }

    /// <summary>
    /// Column sums of the first rowCount rows over the first width columns, each divided by the
    /// query-token count, zero-padded to length.
    /// </summary>
    private Vector<T> QueryMean(Tensor<T> features, int rowCount, int width, int length)
    {
        var mean = new Vector<T>(length);
        if (width <= 0) return mean;

        var divisor = NumOps.FromDouble(_numQueryTokens);
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var sums = rowCount > 0
                ? Engine.ReduceSum(Engine.TensorSlice(features, [0, 0], [rowCount, width]), new[] { 0 }, keepDims: false)
                : new Tensor<T>([width]);
            Engine.TensorDivideScalar(sums, divisor).CopyTo(mean.AsWritableSpan().Slice(0, width));
        }

        return mean;
    }

    /// <summary>
    /// Projects vision features to Q-Former dimension.
    /// </summary>
    private Tensor<T> ProjectVisionToQformer(Tensor<T> visionFeatures)
    {
        int seqLen = visionFeatures.Shape[0];
        if (seqLen == 0 || _qformerHiddenDim == 0 || _visionHiddenDim == 0)
            return Tensor<T>.CreateDefault([seqLen, _qformerHiddenDim], NumOps.Zero);

        // Column j takes vision column min(j * visionDim / qformerDim, visionDim - 1). A gather on the
        // tape, so the vision encoder (patch embedding, CLS token, positions) receives gradient.
        var columns = Enumerable.Range(0, _qformerHiddenDim)
            .Select(j => (int)Math.Min((long)j * _visionHiddenDim / _qformerHiddenDim, _visionHiddenDim - 1))
            .ToArray();
        var rows = Engine.TensorSlice(visionFeatures, [0, 0], [seqLen, _visionHiddenDim]);
        return Engine.TensorGather(rows, new Tensor<int>(columns, [columns.Length]), axis: 1);
    }

    /// <summary>
    /// Applies cross-attention between queries and keys/values.
    /// </summary>
    private Tensor<T> ApplyCrossAttention(ILayer<T> crossAttention, Tensor<T> queries, Tensor<T> keyValues)
    {
        // Combine for attention layer
        int queryLen = queries.Shape[0];
        int kvLen = keyValues.Shape[0];
        int hiddenDim = queries.Shape[1];

        // For MultiHeadAttentionLayer, we need to format input appropriately
        // The layer expects [seqLen, hiddenDim] input
        // We'll use queries as input and provide keyValues as context

        // Simple implementation: attend queries to keyValues
        // Compute attention weights
        double scale = 1.0 / Math.Sqrt(hiddenDim);
        if (queryLen == 0 || hiddenDim == 0)
            return Tensor<T>.CreateDefault([queryLen, hiddenDim], NumOps.Zero);
        if (kvLen == 0)
            throw new ArgumentException("Cross attention needs at least one key/value row.", nameof(keyValues));

        // softmax(Q K^T * scale) V + Q (residual), recorded on the tape: this runs inside
        // ForwardForTraining, so the queries (and every Q-Former layer before this one) and the vision
        // features must keep their gradient through the cross-attention.
        var q2 = Engine.TensorSlice(queries, [0, 0], [queryLen, hiddenDim]);
        var kv = Engine.TensorSlice(keyValues, [0, 0], [kvLen, hiddenDim]);
        var scores = Engine.TensorMultiplyScalar(
            Engine.TensorMatMul(q2, Engine.TensorTranspose(kv)), NumOps.FromDouble(scale));   // [queryLen, kvLen]
        Tensor<T> maxScore;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            // The row max only stabilises the exponent; softmax is invariant to it, so it is a constant.
            maxScore = Engine.ReduceMax(scores, new[] { 1 }, keepDims: true);
        }
        var expScores = Engine.TensorExp(Engine.TensorSubtract(scores, maxScore));
        var weights = Engine.TensorDivide(expScores, Engine.ReduceSum(expScores, new[] { 1 }, keepDims: true));
        return Engine.TensorAdd(q2, Engine.TensorMatMul(weights, kv));
    }

    /// <summary>
    /// Computes ITM score using native layers.
    /// </summary>
    private T ComputeItmNative(Tensor<T> image, string text)
    {
        // Get Q-Former features with text conditioning
        var qformerFeatures = ExtractQFormerFeatures(image);

        // Get text features
        var textEmbedding = GetTextEmbeddingNative(text);

        // Combine for ITM head
        // Use mean of query features
        var queryMean = QueryMean(
            qformerFeatures, _numQueryTokens, Math.Min(_qformerHiddenDim, qformerFeatures.Shape[1]), _qformerHiddenDim);

        // Pass through ITM head
        if (_itmHead is not null)
        {
            var input = Tensor<T>.FromVector(queryMean);
            var logits = _itmHead.Forward(input);

            // Softmax to get probability
            T exp0 = NumOps.FromDouble(Math.Exp(NumOps.ToDouble(logits[0])));
            T exp1 = NumOps.FromDouble(Math.Exp(NumOps.ToDouble(logits[1])));
            T sum = NumOps.Add(exp0, exp1);

            return NumOps.Divide(exp1, sum); // Return probability of match
        }

        // Fallback to cosine similarity
        return ComputeSimilarity(textEmbedding, queryMean);
    }

    #endregion

    #region ONNX Mode Implementation

    /// <summary>
    /// Gets text embedding using ONNX models.
    /// </summary>
    private Vector<T> GetTextEmbeddingOnnx(string text)
    {
        if (!_onnxSupportsTextQueries)
            throw new NotSupportedException("The ONNX Q-Former export does not support the text-query input set.");
        if (_qformer is null)
            throw new InvalidOperationException("Q-Former ONNX session not initialized.");

        var encoded = _tokenizer.Encode(text, new EncodingOptions
        {
            MaxLength = _maxSequenceLength, Padding = true, Truncation = true, AddSpecialTokens = true
        });
        var inputIds = encoded.TokenIds;

        var attentionMask = encoded.AttentionMask is not null
            ? encoded.AttentionMask.ToArray()
            : Enumerable.Repeat(1, inputIds.Count).ToArray();
        if (inputIds.Count == 0 || inputIds.Count > _maxSequenceLength || attentionMask.Length != inputIds.Count)
            throw new InvalidOperationException("ONNX tokenizer must return matching nonempty token and mask sequences within the configured context.");
        var configuration = OnnxConfiguration ?? throw new InvalidOperationException("ONNX graph configuration is missing.");
        var graph = configuration.Graphs[OnnxModelRole.QueryTransformer];
        graph.RequireInput("input_ids", OnnxTensors.TensorElementType.Int64, 1, inputIds.Count);
        graph.RequireInput("attention_mask", OnnxTensors.TensorElementType.Int64, 1, attentionMask.Length);

        // Create input tensor
        var inputIdsTensor = new OnnxTensors.DenseTensor<long>([1, inputIds.Count]);
        for (int i = 0; i < inputIds.Count; i++)
        {
            inputIdsTensor[0, i] = inputIds[i];
        }

        var attentionMaskTensor = new OnnxTensors.DenseTensor<long>([1, inputIds.Count]);
        for (int i = 0; i < inputIds.Count; i++)
        {
            attentionMaskTensor[0, i] = attentionMask[i];
        }

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputIdsTensor),
            NamedOnnxValue.CreateFromTensor("attention_mask", attentionMaskTensor)
        };

        using var results = _qformer.Run(inputs, new[] { _queryOutputName });
        var output = results.First().AsTensor<float>();
        OnnxEmbeddingContract.Validate(output, _embeddingDimension,
            OnnxEmbeddingLayouts.BatchedVector | OnnxEmbeddingLayouts.TokenFeatures, OnnxModelRole.QueryTransformer);

        // Preserve mean pooling for text, without truncating a mismatched graph width.
        // Text sequence length is not a claim about the number of learned visual queries.
        var embedding = new Vector<T>(_embeddingDimension);
        int tokens = output.Rank == 3 ? output.Dimensions[1] : 1;
        for (int column = 0; column < _embeddingDimension; column++)
        {
            double sum = 0;
            for (int token = 0; token < tokens; token++) sum += output.GetValue(token * _embeddingDimension + column);
            embedding[column] = NumOps.FromDouble(sum / tokens);
        }

        return VectorHelper.Normalize(embedding);
    }

    /// <summary>
    /// Extracts Q-Former features using ONNX models.
    /// </summary>
    private Tensor<T> ExtractQFormerFeaturesOnnx(Tensor<T> image)
    {
        if (!_onnxSupportsImageQueries)
            throw new NotSupportedException("The ONNX Q-Former export does not support visual queries.");
        if (_visionEncoder is null || _qformer is null)
            throw new InvalidOperationException("ONNX sessions not initialized.");

        // Run vision encoder
        var imageInput = PrepareImageForOnnx(image);
        var visionInputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("pixel_values", imageInput)
        };

        // Keep the first result alive through the second Run; no full feature clone is needed.
        using var visionResults = _visionEncoder.Run(visionInputs, new[] { _visionOutputName });
        var visionOutput = visionResults.First().AsTensor<float>();
        OnnxEmbeddingContract.Validate(visionOutput, _visionHiddenDim, OnnxEmbeddingLayouts.TokenFeatures, OnnxModelRole.ImageEncoder);
        var configuration = OnnxConfiguration ?? throw new InvalidOperationException("ONNX graph configuration is missing.");
        configuration.Graphs[OnnxModelRole.QueryTransformer].RequireInput("encoder_hidden_states",
            OnnxTensors.TensorElementType.Float, visionOutput.Dimensions.ToArray());

        // Run Q-Former with vision features
        var qformerInputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("encoder_hidden_states", visionOutput)
        };

        using var qformerResults = _qformer.Run(qformerInputs, new[] { _queryOutputName });
        var qformerOutput = qformerResults.First().AsTensor<float>();
        if (qformerOutput.Rank != 3 || qformerOutput.Dimensions[1] != _numQueryTokens)
            throw new InvalidOperationException($"ONNX Q-Former output must contain NumQueryTokens {_numQueryTokens} visual queries.");
        return OnnxEmbeddingContract.ReadSequenceTensor<T>(qformerOutput, _embeddingDimension, OnnxModelRole.QueryTransformer);
    }

    /// <summary>
    /// Computes ITM score using ONNX models.
    /// </summary>
    private T ComputeItmOnnx(Tensor<T> image, string text)
    {
        // For ONNX mode, use embedding similarity as approximation
        var imageEmbedding = GetImageEmbedding(image);
        var textEmbedding = GetTextEmbedding(text);
        return ComputeSimilarity(textEmbedding, imageEmbedding);
    }

    /// <summary>
    /// Prepares image tensor for ONNX inference.
    /// </summary>
    private OnnxTensors.DenseTensor<float> PrepareImageForOnnx(Tensor<T> image)
    {
        bool is3D = image.Shape.Length == 3;
        int channels = is3D ? image.Shape[0] : image.Shape[1];
        int height = is3D ? image.Shape[1] : image.Shape[2];
        int width = is3D ? image.Shape[2] : image.Shape[3];

        var onnxTensor = new OnnxTensors.DenseTensor<float>([1, channels, height, width]);

        for (int c = 0; c < channels; c++)
        {
            for (int h = 0; h < height; h++)
            {
                for (int w = 0; w < width; w++)
                {
                    T value = is3D ? image[c, h, w] : image[0, c, h, w];
                    onnxTensor[0, c, h, w] = (float)NumOps.ToDouble(value);
                }
            }
        }

        return onnxTensor;
    }

    #endregion

    #region Generation Helpers

    /// <summary>
    /// Projects Q-Former features to language model space.
    /// </summary>
    private Tensor<T> ProjectToLmSpace(Tensor<T> qformerFeatures)
    {
        if (_languageModelProjection is null)
        {
            // Simple identity/reshape if no projection layer
            return qformerFeatures;
        }

        int numQueries = qformerFeatures.Shape[0];
        var projected = Tensor<T>.CreateDefault([numQueries, _lmHiddenDim], NumOps.Zero);

        int featureWidth = qformerFeatures.Shape[1];
        for (int q = 0; q < numQueries; q++)
        {
            // Each query row goes through the projection on its own (a fresh copy, as before).
            Tensor<T> queryVec;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                queryVec = Engine.Reshape(Engine.TensorSlice(qformerFeatures, [q, 0], [1, featureWidth]), [featureWidth]).Clone();
            }

            var projVec = _languageModelProjection.Forward(queryVec);
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                projected.SetSlice(0, q, Engine.TensorSlice(Engine.Reshape(projVec, [projVec.Length]), [0], [_lmHiddenDim]));
            }
        }

        return projected;
    }

    /// <summary>
    /// Generates text using the language model.
    /// </summary>
    private string GenerateWithLm(
        Tensor<T> projectedFeatures,
        string? prompt,
        int maxLength,
        int numBeams,
        double temperature)
    {
        if (_useNativeMode)
        {
            // Native mode: simplified autoregressive generation
            return GenerateNative(projectedFeatures, prompt, maxLength, temperature);
        }
        else
        {
            // ONNX mode: use LLM model
            return GenerateOnnx(projectedFeatures, prompt, maxLength);
        }
    }

    /// <summary>
    /// Generates text using native layers with autoregressive decoding.
    /// </summary>
    /// <remarks>
    /// Uses the LM decoder layers and LM head to generate text autoregressively.
    /// The visual features from Q-Former are used as encoder output for cross-attention
    /// in the decoder layers.
    /// </remarks>
    private string GenerateNative(Tensor<T> features, string? prompt, int maxLength, double temperature)
    {
        if (_lmDecoderLayers.Count == 0 || _lmHead is null || _textTokenEmbedding is null)
        {
            throw new InvalidOperationException("LM decoder layers and head must be initialized for native text generation.");
        }

        // Clamp temperature to valid range
        temperature = Math.Max(0.1, Math.Min(temperature, 2.0));

        // Initialize the prefix with BOS token or prompt tokens.
        List<int> prefix;
        if (prompt is not null && prompt.Length > 0)
        {
            var encoded = _tokenizer.Encode(prompt);
            prefix = new List<int>(encoded.TokenIds);
        }
        else
        {
            // Resolve BOS from the configured tokenizer — BLIP-2 supports OPT/Flan-T5/custom
            // tokenizers whose BOS is not the BERT-style id 1.
            prefix = [GetBosTokenIdNative()];
        }

        // Resolve EOS/PAD from the configured tokenizer rather than hard-coding BERT ids:
        // a mismatched EOS makes generation run to the full budget, and suppressing a wrong
        // PAD id can drop a valid token. PAD is optional → null means "no suppression".
        int eosTokenId = GetEosTokenIdNative();
        int? padTokenId = GetPadTokenIdNative();

        // Running token sequence (prefix + emitted). The shared AutoregressiveDecoder owns the loop +
        // temperature sampling + EOS stop + PAD suppression; the closure runs the per-step decoder
        // forward (embed -> project to LM hidden -> decoder layers cross-attending visual features ->
        // last-position LM head) and returns the next-token logits. Bounded by both maxLength (steps)
        // and the model's max sequence length.
        var seq = new List<int>(prefix);
        int budget = Math.Max(0, Math.Min(maxLength, _maxSequenceLength - prefix.Count));
        var options = new Generation.SamplingOptions { Temperature = temperature };

        var newTokens = Generation.AutoregressiveDecoder<T>.Decode(
            stepLogits: prev =>
            {
                if (prev.HasValue) seq.Add(prev.Value);
                int seqLen = seq.Count;

                // Create input tensor for current sequence
                var inputTensor = Tensor<T>.CreateDefault([seqLen], NumOps.Zero);
                for (int i = 0; i < seqLen; i++)
                {
                    inputTensor[i] = NumOps.FromDouble(seq[i]);
                }

                // Get token embeddings
                var embeddings = _textTokenEmbedding.Forward(inputTensor);

                // Reshape embeddings to [seqLen, hiddenDim] for decoder, projecting to LM hidden dim
                var decoderInput = Tensor<T>.CreateDefault([seqLen, _lmHiddenDim], NumOps.Zero);
                int embDim = embeddings.Shape.Length > 1 ? embeddings.Shape[1] : _qformerHiddenDim;
                for (int i = 0; i < seqLen; i++)
                {
                    for (int j = 0; j < _lmHiddenDim; j++)
                    {
                        if (j < embDim)
                        {
                            decoderInput[i, j] = embeddings.Shape.Length > 1 ? embeddings[i, j] : embeddings[i];
                        }
                        else
                        {
                            decoderInput[i, j] = NumOps.Zero;
                        }
                    }
                }

                // Pass through decoder layers with visual features as encoder output
                var decoderOutput = decoderInput;
                foreach (var decoderLayer in _lmDecoderLayers)
                {
                    decoderOutput = decoderLayer.Forward(decoderOutput, features);
                }

                // Get logits for last position only, then project to vocabulary via LM head
                var lastPositionHidden = Tensor<T>.CreateDefault([_lmHiddenDim], NumOps.Zero);
                for (int j = 0; j < _lmHiddenDim; j++)
                {
                    lastPositionHidden[j] = decoderOutput[seqLen - 1, j];
                }

                var logits = _lmHead.Forward(lastPositionHidden);
                var v = new Vector<T>(_vocabularySize);
                for (int i = 0; i < _vocabularySize; i++)
                {
                    v[i] = logits[i];
                }
                return v;
            },
            maxNewTokens: budget,
            options: options,
            isEndToken: t => t == eosTokenId,
            suppressToken: t => padTokenId.HasValue && t == padTokenId.Value);

        var generatedTokens = new List<int>(prefix);
        generatedTokens.AddRange(newTokens);

        // Decode generated tokens to text
        return _tokenizer.Decode(generatedTokens);
    }

    /// <summary>
    /// Resolves the BOS token id from the configured tokenizer (BOS → CLS fallback), so native
    /// generation works across OPT/Flan-T5/BERT-style tokenizers rather than assuming a fixed id.
    /// </summary>
    private int GetBosTokenIdNative()
    {
        var specialTokens = _tokenizer.SpecialTokens;
        if (specialTokens is not null && !string.IsNullOrEmpty(specialTokens.BosToken))
        {
            return _tokenizer.Vocabulary.GetTokenId(specialTokens.BosToken);
        }
        if (specialTokens is not null && !string.IsNullOrEmpty(specialTokens.ClsToken))
        {
            return _tokenizer.Vocabulary.GetTokenId(specialTokens.ClsToken);
        }
        return 1; // BERT-style default BOS
    }

    /// <summary>
    /// Resolves the EOS token id from the configured tokenizer (EOS → SEP fallback). A correct
    /// EOS is what lets generation stop early instead of running to the full token budget.
    /// </summary>
    private int GetEosTokenIdNative()
    {
        var specialTokens = _tokenizer.SpecialTokens;
        if (specialTokens is not null && !string.IsNullOrEmpty(specialTokens.EosToken))
        {
            return _tokenizer.Vocabulary.GetTokenId(specialTokens.EosToken);
        }
        if (specialTokens is not null && !string.IsNullOrEmpty(specialTokens.SepToken))
        {
            return _tokenizer.Vocabulary.GetTokenId(specialTokens.SepToken);
        }
        return 2; // default EOS
    }

    /// <summary>
    /// Resolves the PAD token id from the configured tokenizer, or null when the tokenizer
    /// defines no PAD token — in which case no token is suppressed (suppressing a guessed PAD id
    /// could silently drop a valid token).
    /// </summary>
    private int? GetPadTokenIdNative()
    {
        var specialTokens = _tokenizer.SpecialTokens;
        if (specialTokens is not null && !string.IsNullOrEmpty(specialTokens.PadToken))
        {
            return _tokenizer.Vocabulary.GetTokenId(specialTokens.PadToken);
        }
        return null;
    }

    /// <summary>
    /// Generates text using ONNX language model.
    /// </summary>
    private string GenerateOnnx(Tensor<T> features, string? prompt, int maxLength)
    {
        if (_languageModel is null)
            throw new InvalidOperationException("Language model ONNX session not initialized.");

        // Prepare visual features for LLM
        var visualFeatures = new OnnxTensors.DenseTensor<float>(
            [1, features.Shape[0], features.Shape[1]]);

        for (int q = 0; q < features.Shape[0]; q++)
        {
            for (int d = 0; d < features.Shape[1]; d++)
            {
                visualFeatures[0, q, d] = (float)NumOps.ToDouble(features[q, d]);
            }
        }

        // Encode prompt if provided
        List<int> inputIds;
        if (prompt is not null && prompt.Length > 0)
        {
            var encoded = _tokenizer.Encode(prompt);
            inputIds = encoded.TokenIds;
        }
        else
        {
            inputIds = [1]; // BOS token
        }

        var inputIdsTensor = new OnnxTensors.DenseTensor<long>([1, inputIds.Count]);
        for (int i = 0; i < inputIds.Count; i++)
        {
            inputIdsTensor[0, i] = inputIds[i];
        }

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("encoder_hidden_states", visualFeatures),
            NamedOnnxValue.CreateFromTensor("input_ids", inputIdsTensor)
        };

        // Run generation
        using var results = _languageModel.Run(inputs);
        var outputIds = results.First().AsTensor<long>();

        // Convert output IDs to list
        var generatedIds = new List<int>();
        for (int i = 0; i < outputIds.Length; i++)
        {
            generatedIds.Add((int)outputIds[0, i]);
        }

        return _tokenizer.Decode(generatedIds);
    }

    /// <summary>
    /// Scores a caption against Q-Former features.
    /// </summary>
    private T ScoreCaption(Tensor<T> qformerFeatures, string caption)
    {
        var textEmbedding = GetTextEmbedding(caption);

        // Average Q-Former features
        var queryMean = new Vector<T>(_embeddingDimension);
        int dim = Math.Min(_embeddingDimension, qformerFeatures.Shape[1]);
        for (int d = 0; d < dim; d++)
        {
            T sum = NumOps.Zero;
            for (int q = 0; q < _numQueryTokens; q++)
            {
                sum = NumOps.Add(sum, qformerFeatures[q, d]);
            }
            queryMean[d] = NumOps.Divide(sum, NumOps.FromDouble(_numQueryTokens));
        }

        queryMean = VectorHelper.Normalize(queryMean);
        return ComputeSimilarity(textEmbedding, queryMean);
    }

    /// <summary>
    /// Gets cross-attention weights for visual grounding.
    /// </summary>
    private Tensor<T> GetCrossAttentionWeights(Tensor<T> image, string description)
    {
        // Simplified: return uniform attention weights
        int numPatches = (_imageSize / _patchSize) * (_imageSize / _patchSize);
        var weights = Tensor<T>.CreateDefault([_numQueryTokens, numPatches], NumOps.Zero);

        T uniform = NumOps.FromDouble(1.0 / numPatches);
        for (int q = 0; q < _numQueryTokens; q++)
        {
            for (int p = 0; p < numPatches; p++)
            {
                weights[q, p] = uniform;
            }
        }

        return weights;
    }

    /// <summary>
    /// Converts attention weights to bounding box.
    /// </summary>
    private Vector<T> AttentionToBoundingBox(Tensor<T> attentionWeights)
    {
        int gridSize = _imageSize / _patchSize;

        // Average attention across queries
        var avgAttention = new T[gridSize * gridSize];
        for (int p = 0; p < gridSize * gridSize; p++)
        {
            T sum = NumOps.Zero;
            for (int q = 0; q < _numQueryTokens; q++)
            {
                sum = NumOps.Add(sum, attentionWeights[q, p]);
            }
            avgAttention[p] = NumOps.Divide(sum, NumOps.FromDouble(_numQueryTokens));
        }

        // Find max attention patch
        int maxIdx = 0;
        T maxVal = avgAttention[0];
        for (int p = 1; p < avgAttention.Length; p++)
        {
            if (NumOps.GreaterThan(avgAttention[p], maxVal))
            {
                maxVal = avgAttention[p];
                maxIdx = p;
            }
        }

        // Convert to bounding box (simple: just the patch location)
        int row = maxIdx / gridSize;
        int col = maxIdx % gridSize;

        double patchSizeNorm = 1.0 / gridSize;
        var bbox = new Vector<T>(4);
        bbox[0] = NumOps.FromDouble(col * patchSizeNorm);           // x1
        bbox[1] = NumOps.FromDouble(row * patchSizeNorm);           // y1
        bbox[2] = NumOps.FromDouble((col + 1) * patchSizeNorm);     // x2
        bbox[3] = NumOps.FromDouble((row + 1) * patchSizeNorm);     // y2

        return bbox;
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Validates the shape of an input image tensor.
    /// </summary>
    private void ValidateImageShape(Tensor<T> image)
    {
        if (image.Shape.Length != 3 && image.Shape.Length != 4)
            throw new ArgumentException($"Image tensor must have 3 or 4 dimensions, got {image.Shape.Length}.");
        if (!_useNativeMode && image.Rank == 4 && image.Shape[0] != 1)
            throw new ArgumentException("ONNX image encoder requires a single image, not a batch.", nameof(image));

        bool is3D = image.Shape.Length == 3;
        int channels = is3D ? image.Shape[0] : image.Shape[1];
        int height = is3D ? image.Shape[1] : image.Shape[2];
        int width = is3D ? image.Shape[2] : image.Shape[3];

        if (channels != 3)
            throw new ArgumentException($"Image must have 3 channels (RGB), got {channels}.");
        if (height != _imageSize || width != _imageSize)
            throw new ArgumentException($"Image must be {_imageSize}x{_imageSize}, got {height}x{width}.");
    }

    /// <summary>
    /// Applies softmax normalization to scores.
    /// </summary>
    private Dictionary<string, T> SoftmaxScores(Dictionary<string, T> scores)
    {
        // Find max for numerical stability
        T maxScore = scores.Values.First();
        foreach (var score in scores.Values)
        {
            if (NumOps.GreaterThan(score, maxScore))
                maxScore = score;
        }

        // Compute exp(score - max)
        var expScores = new Dictionary<string, T>();
        T sumExp = NumOps.Zero;
        foreach (var kvp in scores)
        {
            T expScore = NumOps.FromDouble(Math.Exp(NumOps.ToDouble(NumOps.Subtract(kvp.Value, maxScore))));
            expScores[kvp.Key] = expScore;
            sumExp = NumOps.Add(sumExp, expScore);
        }

        // Normalize
        var normalized = new Dictionary<string, T>();
        foreach (var kvp in expScores)
        {
            normalized[kvp.Key] = NumOps.Divide(kvp.Value, sumExp);
        }

        return normalized;
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return Accelerate(input, () =>
        {
            // For BLIP-2, prediction depends on the task
            // Default: return Q-Former features
            return ExtractQFormerFeatures(input);
        });
    }

    /// <summary>
    /// Forward pass through Q-Former and vision encoder.
    /// </summary>
    public Tensor<T> Forward(Tensor<T> input)
    {


        // Extract Q-Former features
        return ExtractQFormerFeatures(input);
    }

    /// <summary>
    /// Accumulates gradients for query tokens and positional embeddings from the backward pass.
    /// </summary>
    private void AccumulateQueryTokenGradients(Tensor<T> gradient)
    {
        if (_queryTokensGradients is null || _queryPositionalEmbeddingsGradients is null)
            return;

        // The gradient shape should be [numQueryTokens, hiddenDim] or compatible
        int rows = Math.Min(gradient.Shape[0], _numQueryTokens);
        int cols = gradient.Shape.Length > 1 ? Math.Min(gradient.Shape[1], _qformerHiddenDim) : _qformerHiddenDim;

        // Accumulate gradients to query tokens
        // Since query tokens are added with positional embeddings, both receive the same gradient
        if (rows <= 0 || cols <= 0)
            return;

        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            // gradient[i, j], or gradient[i] for every j of a 1D gradient
            var block = gradient.Shape.Length > 1
                ? Engine.TensorSlice(gradient, [0, 0], [rows, cols])
                : Engine.TensorBroadcastTo(Engine.Reshape(Engine.TensorSlice(gradient, [0], [rows]), [rows, 1]), [rows, cols]);

            // Accumulate (add to existing gradients for mini-batch accumulation)
            AddIntoTopLeft(_queryTokensGradients, block, rows, cols);
            AddIntoTopLeft(_queryPositionalEmbeddingsGradients, block, rows, cols);
        }
    }

    /// <summary>Adds a [rows, cols] block into the top-left corner of a 2D tensor, in place.</summary>
    private void AddIntoTopLeft(Tensor<T> target, Tensor<T> block, int rows, int cols)
    {
        int targetRows = target.Shape[0];
        int targetCols = target.Shape[1];
        if (rows == targetRows && cols == targetCols)
        {
            Engine.TensorAddInPlace(target, block);
            return;
        }

        // Untouched entries keep their exact values (x + 0 would turn -0 into +0).
        var updated = Engine.TensorAdd(target, PadToShape(block, rows, cols, targetRows, targetCols));
        var touched = PadToShape(OnesBlock(rows, cols), rows, cols, targetRows, targetCols);
        Engine.TensorWhere(touched, updated, target).CopyTo(target.AsWritableSpan());
    }

    /// <summary>Zero-pads a [rows, cols] block on the right and bottom to [targetRows, targetCols].</summary>
    private Tensor<T> PadToShape(Tensor<T> block, int rows, int cols, int targetRows, int targetCols)
    {
        var padded = block;
        if (cols < targetCols)
            padded = Engine.TensorConcatenate(new[] { padded, new Tensor<T>([rows, targetCols - cols]) }, 1);
        if (rows < targetRows)
            padded = Engine.TensorConcatenate(new[] { padded, new Tensor<T>([targetRows - rows, targetCols]) }, 0);
        return padded;
    }

    private Tensor<T> OnesBlock(int rows, int cols)
    {
        var ones = new Tensor<T>([rows, cols]);
        ones.Fill(NumOps.One);
        return ones;
    }

    // UpdateParameters applied a GRADIENT STEP, but its one-argument form is the value setter and every caller passes values -- the override corrupted the model. Removed under AIDN082.
    /// <inheritdoc/>
    /// <remarks>The training forward is the Q-Former feature path prediction uses, recorded on the tape.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => ExtractQFormerFeatures(input);
    /// <summary>
    /// Gets the gradients for all BLIP-2 trainable parameters.
    /// </summary>
    private Vector<T> GetBlip2ParameterGradients()
    {
        var gradients = new List<T>();

        // Gradients for query tokens (accumulated during backward)
        if (_queryTokens is not null && _queryTokensGradients is not null)
        {
            for (int i = 0; i < _queryTokensGradients.Shape[0]; i++)
            {
                for (int j = 0; j < _queryTokensGradients.Shape[1]; j++)
                {
                    gradients.Add(_queryTokensGradients[i, j]);
                }
            }
        }
        else if (_queryTokens is not null)
        {
            // Fallback to zeros if gradients not accumulated
            for (int i = 0; i < _queryTokens.Shape[0] * _queryTokens.Shape[1]; i++)
            {
                gradients.Add(NumOps.Zero);
            }
        }

        // Gradients for query positional embeddings
        if (_queryPositionalEmbeddings is not null && _queryPositionalEmbeddingsGradients is not null)
        {
            for (int i = 0; i < _queryPositionalEmbeddingsGradients.Shape[0]; i++)
            {
                for (int j = 0; j < _queryPositionalEmbeddingsGradients.Shape[1]; j++)
                {
                    gradients.Add(_queryPositionalEmbeddingsGradients[i, j]);
                }
            }
        }
        else if (_queryPositionalEmbeddings is not null)
        {
            // Fallback to zeros if gradients not accumulated
            for (int i = 0; i < _queryPositionalEmbeddings.Shape[0] * _queryPositionalEmbeddings.Shape[1]; i++)
            {
                gradients.Add(NumOps.Zero);
            }
        }

        // Get layer gradients
        foreach (var layer in _qformerSelfAttentionLayers)
        {
            var layerGrads = layer.GetParameterGradients();
            for (int i = 0; i < layerGrads.Length; i++)
            {
                gradients.Add(layerGrads[i]);
            }
        }

        foreach (var layer in _qformerCrossAttentionLayers)
        {
            var layerGrads = layer.GetParameterGradients();
            for (int i = 0; i < layerGrads.Length; i++)
            {
                gradients.Add(layerGrads[i]);
            }
        }

        foreach (var layer in _qformerFeedForwardLayers)
        {
            var layerGrads = layer.GetParameterGradients();
            for (int i = 0; i < layerGrads.Length; i++)
            {
                gradients.Add(layerGrads[i]);
            }
        }

        // Get projection head gradients
        if (_itmHead is not null)
        {
            var headGrads = _itmHead.GetParameterGradients();
            for (int i = 0; i < headGrads.Length; i++)
            {
                gradients.Add(headGrads[i]);
            }
        }

        if (_itcProjection is not null)
        {
            var projGrads = _itcProjection.GetParameterGradients();
            for (int i = 0; i < projGrads.Length; i++)
            {
                gradients.Add(projGrads[i]);
            }
        }

        if (_languageModelProjection is not null)
        {
            var lmProjGrads = _languageModelProjection.GetParameterGradients();
            for (int i = 0; i < lmProjGrads.Length; i++)
            {
                gradients.Add(lmProjGrads[i]);
            }
        }

        // Get LM decoder layer gradients
        foreach (var layer in _lmDecoderLayers)
        {
            var layerGrads = layer.GetParameterGradients();
            for (int i = 0; i < layerGrads.Length; i++)
            {
                gradients.Add(layerGrads[i]);
            }
        }

        // Get LM head gradients
        if (_lmHead is not null)
        {
            var lmHeadGrads = _lmHead.GetParameterGradients();
            for (int i = 0; i < lmHeadGrads.Length; i++)
            {
                gradients.Add(lmHeadGrads[i]);
            }
        }

        return new Vector<T>([.. gradients]);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ImageSize", _imageSize },
                { "EmbeddingDimension", _embeddingDimension },
                { "NumQueryTokens", _numQueryTokens },
                { "QFormerHiddenDim", _qformerHiddenDim },
                { "VisionHiddenDim", _visionHiddenDim },
                { "LmHiddenDim", _lmHiddenDim },
                { "NumQformerLayers", _numQformerLayers },
                { "NumHeads", _numHeads },
                { "NumLmDecoderLayers", _numLmDecoderLayers },
                { "VocabularySize", _vocabularySize },
                { "LanguageModelBackbone", _languageModelBackbone.ToString() },
                { "UseNativeMode", _useNativeMode },
                { "InputSize", _imageSize * _imageSize * 3 },
                { "OutputSize", _embeddingDimension },
                { "ParameterCount", GetParameterCount() },
                { "TaskType", Architecture.TaskType.ToString() },
                { "LayerCount", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
        if (!_useNativeMode)
        {
            foreach (string nativeOnly in new[] { "QFormerHiddenDim", "VisionHiddenDim", "LmHiddenDim",
                "NumQformerLayers", "NumHeads", "NumLmDecoderLayers", "VocabularySize" })
                metadata.AdditionalInfo.Remove(nativeOnly);
            if (!_onnxSupportsImageQueries) metadata.AdditionalInfo.Remove("NumQueryTokens");
            metadata.AdditionalInfo["VisionFeatureDimension"] = _visionHiddenDim;
            metadata.AdditionalInfo[nameof(OnnxConfiguration)] = OnnxConfiguration
                ?? throw new InvalidOperationException("ONNX graph configuration is missing.");
        }
        return metadata;
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _visionEncoder?.Dispose();
            _qformer?.Dispose();
            _languageModel?.Dispose();
        }

        base.Dispose(disposing);
    }

    #endregion

    #region IMultimodalEmbedding Interface (Standard API)

    /// <inheritdoc/>
    public Vector<T> EncodeText(string text)
    {
        return GetTextEmbedding(text);
    }

    /// <inheritdoc/>
    public Task<Vector<T>> EmbedAsync(string text)
    {
        return Task.FromResult(EncodeText(text));
    }

    /// <inheritdoc/>
    public Matrix<T> EncodeTextBatch(IEnumerable<string> texts)
    {
        var embeddings = GetTextEmbeddings(texts).ToList();
        if (embeddings.Count == 0)
        {
            return new Matrix<T>(0, EmbeddingDimension);
        }

        var matrix = new Matrix<T>(embeddings.Count, embeddings[0].Length);
        int width = embeddings[0].Length;
        var destination = matrix.AsWritableSpan();
        for (int i = 0; i < embeddings.Count; i++)
        {
            // Row i holds embedding i; a shorter embedding leaves the rest of its row zero.
            var source = embeddings[i].AsSpan();
            if (source.Length > width)
                throw new ArgumentOutOfRangeException(nameof(embeddings),
                    $"Embedding {i} has {source.Length} values but the batch width is {width}.");
            source.CopyTo(destination.Slice(i * width, width));
        }
        return matrix;
    }

    /// <inheritdoc/>
    public Task<Matrix<T>> EmbedBatchAsync(IEnumerable<string> texts)
    {
        return Task.FromResult(EncodeTextBatch(texts));
    }

    /// <inheritdoc/>
    public Vector<T> EncodeImage(double[] imageData)
    {
        // Convert double[] to Tensor<T> in CHW format
        var tensor = ConvertToTensor(imageData);
        return GetImageEmbedding(tensor);
    }

    /// <inheritdoc/>
    public Matrix<T> EncodeImageBatch(IEnumerable<double[]> imageDataBatch)
    {
        var tensors = imageDataBatch.Select(ConvertToTensor);
        var embeddings = GetImageEmbeddings(tensors).ToList();
        if (embeddings.Count == 0)
        {
            return new Matrix<T>(0, EmbeddingDimension);
        }

        var matrix = new Matrix<T>(embeddings.Count, embeddings[0].Length);
        int width = embeddings[0].Length;
        var destination = matrix.AsWritableSpan();
        for (int i = 0; i < embeddings.Count; i++)
        {
            // Row i holds embedding i; a shorter embedding leaves the rest of its row zero.
            var source = embeddings[i].AsSpan();
            if (source.Length > width)
                throw new ArgumentOutOfRangeException(nameof(embeddings),
                    $"Embedding {i} has {source.Length} values but the batch width is {width}.");
            source.CopyTo(destination.Slice(i * width, width));
        }
        return matrix;
    }

    /// <inheritdoc/>
    public Dictionary<string, T> ZeroShotClassify(double[] imageData, IEnumerable<string> labels)
    {
        var tensor = ConvertToTensor(imageData);
        return ZeroShotClassify(tensor, labels);
    }

    /// <summary>
    /// Converts a double[] image to Tensor format.
    /// </summary>
    private Tensor<T> ConvertToTensor(double[] imageData)
    {
        if (imageData == null || imageData.Length == 0)
        {
            throw new ArgumentException("Image data cannot be null or empty.", nameof(imageData));
        }

        int channels = 3;
        if (imageData.Length % channels != 0)
        {
            throw new ArgumentException($"Image data length ({imageData.Length}) must be divisible by {channels} channels.", nameof(imageData));
        }

        int pixels = imageData.Length / channels;
        int size = (int)Math.Sqrt(pixels);
        if (size * size != pixels)
        {
            throw new ArgumentException($"Image must be square. Got {pixels} pixels which is not a perfect square.", nameof(imageData));
        }

        var tensor = new Tensor<T>(new[] { channels, size, size });
        int idx = 0;
        for (int c = 0; c < channels; c++)
        {
            for (int h = 0; h < size; h++)
            {
                for (int w = 0; w < size; w++)
                {
                    tensor[c, h, w] = NumOps.FromDouble(imageData[idx++]);
                }
            }
        }
        return tensor;
    }

    #endregion

}
