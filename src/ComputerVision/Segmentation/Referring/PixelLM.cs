using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.VisionLanguage.Interfaces;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.Referring;

/// <summary>
/// PixelLM: Pixel Reasoning with Large Multimodal Model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Multi-target reasoning segmentation. Complex text-to-mask segmentation.
///
/// Common use cases:
/// - Multi-target reasoning segmentation
/// - Complex text-to-mask segmentation
/// - Pixel-level reasoning from language
/// - Detailed visual grounding
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Lightweight pixel decoder with codebook tokens
/// - Multi-scale feature integration for segmentation
/// - Handles multiple target masks from a single query
/// - End-to-end LLM + pixel decoder training
/// </para>
/// <para>
/// <b>Reference:</b> Ren et al., "PixelLM: Pixel Reasoning with Large Multimodal Model", CVPR 2024.
/// </para>
/// <para>
/// <b>Architecture</b> (MaverickRen/PixelLM, PixelLM-7B): the frozen CLIP ViT-L/14 tower at 448 (32x32 patches),
/// LLaVA-7B (LLaMA, 32,009 tokens) with LoRA r 8 on q_proj and v_proj, LLaVA's two-layer GELU <c>mm_projector</c> on
/// 16x16 resized CLIP tokens, and the lightweight pixel decoder: <c>out_mm_projector</c> and a shared conv neck on CLIP
/// hidden states -2 and -11, a codebook of 2 x 3 <c>[SEG]</c> tokens whose last LLM hidden states go through
/// <c>text_hidden_fcs</c> and are fused per scale, and a SAM-style two-way transformer per scale (see
/// <see cref="PixelLMNetwork{T}"/>). <see cref="SegmentFromExpression"/> runs the LLM on the LLaVA prompt with the
/// expression followed by the codebook tokens; <see cref="NeuralNetworkBase{T}.Predict"/> does so for every class name
/// (<see cref="Models.Options.TextQueriedSegmentationOptions"/>) and returns one mask logit map per class. The text is
/// tokenized with Vicuna's SentencePiece model when <see cref="PixelLMOptions.TokenizerPath"/> or
/// <see cref="PixelLMOptions.TokenizerModel"/> is set, and as LLaMA byte pieces otherwise. The <c>textEncoder</c> the
/// constructors take only serves the base class's class-name vocabulary; PixelLM's own path does not read it.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a PixelLM model for multi-target reasoning segmentation
/// // Any CLIP-style ITextEncoder supplies the text embeddings, e.g. a CLIP model from VisionLanguage.Encoders.
/// // a CLIP-style model (OpenCLIP implements both ITextEncoder and IVisualEncoder)
/// var clipModel = new OpenCLIP&lt;double&gt;(new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512));
/// ITextEncoder&lt;double&gt; textEncoder = clipModel;
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.BinaryClassification,
///     inputHeight: 448, inputWidth: 448, inputDepth: 3, outputSize: 1);
/// var model = new PixelLM&lt;double&gt;(architecture, textEncoder);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new PixelLM&lt;double&gt;(architecture, textEncoder,
///     options: new PixelLMOptions { NumClasses = 1, TokenizerPath = "tokenizer.model" });
///
/// // Or load a pre-trained ONNX model for pixel-level reasoning
/// var onnxModel = new PixelLM&lt;double&gt;(architecture, "pixellm.onnx", textEncoder, options: null);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("PixelLM: Pixel Reasoning with Large Multimodal Model", "https://arxiv.org/abs/2312.02228", Year = 2024, Authors = "Ren et al.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 3e-4, Beta1 = 0.9, Beta2 = 0.95,
                WeightDecay = 0, WarmupSteps = 100,
                Source = "Ren et al. 2024, config table: AdamW with a base learning rate of 3.0e-4, a "
                        + "weight decay of 0, optimizer momentum beta1 0.9 and beta2 0.95, and 100 "
                        + "warmup iterations. The stated batch size of 16 is not declared as a reference "
                        + "batch size: the table gives a base learning rate, and pairing a base rate "
                        + "with a batch size would apply the linear scaling rule to a figure that has "
                        + "already been scaled. Routing is handled by "
                        + "SegmentationModelBase.CreateDefaultOptimizer, which consults "
                        + "PaperOptimizerFactory itself, so no call is inserted here.")]
public partial class PixelLM<T> : Common.ReferringSegmentationBase<T>
{
    private readonly PixelLMOptions _options;

    #region Fields
    // Only PixelLM's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from ReferringSegmentationBase -> SegmentationModelBase.
    private PixelLMNetwork<T>? _network;
    private LlmPromptTokenizer? _tokenizer;
    private HashSet<Tensor<T>>? _trainable;
    private HashSet<ILayer<T>>? _trainableLayers;
    #endregion

    #region Properties
    // SupportsTraining, NumClasses, InputHeight, InputWidth, IsOnnxMode and MaxTextLength (512)
    // are all inherited and say exactly the same thing.
    internal bool UseNativeMode => _useNativeMode;

    /// <inheritdoc />
    /// <remarks>In native mode the network's own <c>text_hidden_fcs</c> projects the segmentation token, so only the
    /// ONNX path, which scores the graph's pixel embeddings, uses the shared projection.</remarks>
    protected override bool UsesSharedSegProjection => !_useNativeMode;

    /// <summary>The CLIP tower, LLM and pixel decoder.</summary>
    internal PixelLMNetwork<T> Network => _network ?? throw new InvalidOperationException("PixelLM has no native network in ONNX mode.");

    private LlmPromptTokenizer Tokenizer => _tokenizer ??= LlmPromptTokenizer.Create(_options.TokenizerPath, _options.TokenizerModel, bosId: 1, byteOffset: 3);

    /// <inheritdoc/>
    /// <remarks>
    /// PixelLM's default optimizer is driven entirely by <see cref="PixelLMOptions"/>, so it
    /// overrides the base's plain-AdamW default rather than accepting it.
    /// </remarks>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        bool isPaperDefault =
            _options.LearningRate == 3e-4 &&
            _options.WeightDecay == 0.0 &&
            _options.OptimizerBatchSize == 16 &&
            _options.OptimizerBeta1 == 0.9 &&
            _options.OptimizerBeta2 == 0.95 &&
            _options.OptimizerEpsilon == 1e-8;

        if (isPaperDefault)
        {
            var paperOptimizer = PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this);
            if (paperOptimizer is not null)
                return paperOptimizer;
        }

        return new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                BatchSize = _options.OptimizerBatchSize,
                InitialLearningRate = _options.LearningRate,
                Beta1 = _options.OptimizerBeta1,
                Beta2 = _options.OptimizerBeta2,
                Epsilon = _options.OptimizerEpsilon,
                WeightDecay = _options.WeightDecay,
                UseAdaptiveBetas = false,
                UseAMSGrad = false,
                EnableGradientClipping = false,
                MaxGradientNorm = 0.0,
            });
    }
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes PixelLM in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">CLIP-style text encoder whose embeddings the pixel embeddings are scored against; the decoder emits embeddings of its TextEmbeddingDimension.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function (default: PixelLM's mask loss, 2 x sigmoid BCE + 0.5 x Dice on the mask
    /// logits).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable PixelLM model.
    /// </para>
    /// </remarks>
    public PixelLM(NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        PixelLMOptions? options = null)
        // The base resolves height/width/channels/numClasses/native-mode from the architecture and
        // defaults `optimizer` lazily via CreateDefaultOptimizer() - which PixelLM overrides above
        // with its options-driven AdamW - so null is passed straight through.
        : base(architecture, optimizer, lossFunction ?? MaskLoss(), textEncoder, Validated(options ??= new PixelLMOptions()))
    {
        _options = options; Options = _options;
        // PixelLM's own fallback input geometry is its CLIP tower's 448x448.
        if (architecture.InputHeight <= 0) _height = _options.ClipImageSize;
        if (architecture.InputWidth <= 0) _width = _options.ClipImageSize;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes PixelLM in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">CLIP-style text encoder whose embeddings the pixel embeddings are scored against; the decoder emits embeddings of its TextEmbeddingDimension.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Model options, or <c>null</c> for the defaults.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained PixelLM from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public PixelLM(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ITextEncoder<T> textEncoder,
        PixelLMOptions? options)
        // The base validates the path, sets ONNX mode, resolves the input geometry and opens the
        // InferenceSession.
        : base(architecture, onnxModelPath, textEncoder, Validated(options ??= new PixelLMOptions()), maxTextLength: 512)
    {
        _options = options; Options = _options;
        // PixelLM's own fallback input geometry is its CLIP tower's 448x448.
        if (architecture.InputHeight <= 0) _height = _options.ClipImageSize;
        if (architecture.InputWidth <= 0) _width = _options.ClipImageSize;
        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options (such as an IgnoreIndex this model
    // cannot honour) fail before the layers are built or the ONNX session opens.
    private static PixelLMOptions Validated(PixelLMOptions options)
    {
        options.Validate();
        return options;
    }
    #endregion

    #region Public Methods
    /// <summary>
    /// Runs a forward pass to produce segmentation logits.
    /// </summary>
    /// <param name="input">The input tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>Segmentation logits tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pass an image to get a per-pixel class prediction map.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? Forward(input) : ClassifyPixels(PredictOnnx(input));

    #endregion

    #region Private Methods
    /// <summary>
    /// PixelLM's mask loss (<c>bce_loss_weight</c> 2.0, <c>dice_loss_weight</c> 0.5) on the mask logits; the LLM's
    /// text cross-entropy needs the answer tokens, which a mask target does not carry.
    /// </summary>
    private static ILossFunction<T> MaskLoss() => new CompositeLossWithLogits<T>(
        (new BinaryCrossEntropyLoss<T>(), 2.0),
        (new DiceLoss<T>(), 0.5));

    /// <summary>The network sizes the options describe.</summary>
    internal static PixelLMConfiguration Configuration(PixelLMOptions o) => new()
    {
        Clip = new ClipVisionConfiguration
        {
            ImageSize = o.ClipImageSize,
            PatchSize = o.ClipPatchSize,
            Hidden = o.ClipHidden,
            Layers = o.ClipLayers,
            Heads = o.ClipHeads,
            Intermediate = o.ClipIntermediate,
        },
        Llm = new LlamaConfiguration
        {
            VocabSize = o.LlmVocabSize,
            Hidden = o.LlmHidden,
            Layers = o.LlmLayers,
            Heads = o.LlmHeads,
            KeyValueHeads = o.LlmHeads,
            Intermediate = o.LlmIntermediate,
            LoraRank = o.LoraRank,
            LoraAlpha = o.LoraAlpha,
            LoraDropout = o.LoraDropout,
        },
        SegTokensPerScale = o.SegTokensPerScale,
        Scales = o.FeatureScales,
        PromptDim = o.PromptDimension,
        DecoderDepth = o.MaskDecoderDepth,
        DecoderMlp = o.MaskDecoderMlpDimension,
        DecoderHeads = o.MaskDecoderHeads,
    };

    /// <summary>
    /// The mask logits <c>[B, K, H, W]</c> of the K class names: each runs as a referring expression.
    /// </summary>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4; if (!hasBatch) input = AddBatchDimension(input);
        var names = _options.ResolveClassNames();
        var perImage = new List<Tensor<T>>(input.Shape[0]);
        for (int b = 0; b < input.Shape[0]; b++)
        {
            var image = Engine.TensorSlice(input, new[] { b, 0, 0, 0 }, new[] { 1, input.Shape[1], input.Shape[2], input.Shape[3] });
            perImage.Add(MaskLogits(image, names));
        }
        var logits = perImage.Count == 1 ? perImage[0] : Engine.TensorConcatenate(perImage.ToArray(), 0);
        return hasBatch ? logits : RemoveBatchDimension(logits);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    public override Tensor<T> ForwardGpu(Tensor<T> input) => Forward(input);

    /// <summary>The mask logits <c>[1, E, H, W]</c> of one image <c>[1, C, H, W]</c> for each expression.</summary>
    private Tensor<T> MaskLogits(Tensor<T> image, IReadOnlyList<string> expressions)
    {
        var network = Network;
        int h = image.Shape[2], w = image.Shape[3], side = network.Configuration.Clip.ImageSize;
        // PixelLM resizes the image to the tower's side; the masks come back at the tower's side, then the image's.
        var resized = h == side && w == side ? image : Engine.Interpolate(image, new[] { side, side }, InterpolateMode.Bilinear, false);
        var (tokens, scales) = network.EncodeImages(resized);
        var masks = new Tensor<T>[expressions.Count];
        for (int k = 0; k < expressions.Count; k++)
        {
            var (before, after) = Prompt(expressions[k]);
            var low = network.DecodeMask(scales, network.CodebookEmbeddings(before, tokens, after));
            var full = Engine.Interpolate(low, new[] { side, side }, InterpolateMode.Bilinear, false);
            masks[k] = h == side && w == side ? full : Engine.Interpolate(full, new[] { h, w }, InterpolateMode.Bilinear, false);
        }
        return masks.Length == 1 ? masks[0] : Engine.TensorConcatenate(masks, 1);
    }

    /// <summary>
    /// LLaVA v1's conversation with the image and the request, answered with the codebook tokens: the ids before the
    /// image tokens and the ids after them (ending with the codebook).
    /// </summary>
    private (int[] Before, int[] After) Prompt(string expression)
    {
        const string system = "A chat between a curious human and an artificial intelligence assistant. "
            + "The assistant gives helpful, detailed, and polite answers to the human's questions.";
        var before = Tokenizer.Encode(system + " USER: ", withBos: true);
        var question = Tokenizer.Encode($"\nWhat is {expression} in this image? Please output segmentation mask. ASSISTANT:", withBos: false);
        var c = Network.Configuration;
        var codebook = Enumerable.Range(c.FirstCodebookId, c.CodebookSize);
        return (before, question.Concat(codebook).ToArray());
    }

    /// <summary>Only the modules PixelLM's training updates (<see cref="PixelLMNetwork{T}.TrainableLayers"/>).</summary>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> candidates)
    {
        _trainable ??= new HashSet<Tensor<T>>(AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(Network.TrainableLayers().ToList()),
            TensorReferenceComparer<Tensor<T>>.Instance);
        return candidates.Where(_trainable.Contains).ToList();
    }

    /// <summary>The frozen modules (the CLIP tower and the LLM's base weights) are frozen parameters of the model.</summary>
    protected override AiDotNet.Models.Parameters.ParameterSlotRole ResolveLayerParameterRole(int layerIndex, AiDotNet.Models.Parameters.ParameterSlotRole declared)
    {
        if (declared != AiDotNet.Models.Parameters.ParameterSlotRole.Trainable || _network is null) return declared;
        _trainableLayers ??= new HashSet<ILayer<T>>(_network.TrainableLayers());
        return _trainableLayers.Contains(Layers[layerIndex]) ? declared : AiDotNet.Models.Parameters.ParameterSlotRole.Frozen;
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        if (_network is not null) _network.Training = isTraining;
    }

    /// <inheritdoc />
    private protected override bool NetworkDropoutActive
    {
        get => _network?.Training ?? false;
        set { if (_network is not null) _network.Training = value; }
    }

    /// <inheritdoc />
    /// <remarks>Adds the prompt encoder's and the decoder's Fourier matrices, which are not layer parameters.</remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareDoubleVector("PixelLMNetwork.FourierMatrices",
            () => _network?.FourierMatrices(),
            value =>
            {
                if (value is null) return;
                (_network ?? throw new InvalidOperationException("The saved model has a native PixelLM network but this instance has none."))
                    .SetFourierMatrices(value);
            });
    }

    /// <inheritdoc />
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        bool hasBatch = input.Rank == 4; if (!hasBatch) input = AddBatchDimension(input);
        var inputData = new float[input.Length];
        NumOps.ToFloatSpan(input.Data.Span.Slice(0, input.Length), inputData);
        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "images";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) };
        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();
        var outputData = new T[outputTensor.Length];
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span, outputData);
        var result = new Tensor<T>(outputTensor.Dimensions.ToArray(), new Vector<T>(outputData));
        if (!hasBatch) result = RemoveBatchDimension(result); return result;
    }
    #endregion

    #region Abstract Implementation
    /// <summary>
    /// Initializes the encoder and decoder layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In native mode, builds the neural network layers.
    /// In ONNX mode, no layers are created.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("PixelLM builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new PixelLMNetwork<T>(Engine, layers, Configuration(_options));
        _network.Initialize(AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        Layers.AddRange(layers);
        _encoderLayerEnd = _network.ClipLayers.Count;
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Collects metadata describing this model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns a summary for saving or display.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "PixelLM" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };
    // Dispose is inherited: SegmentationModelBase already disposes _onnxSession and latches
    // _disposed, and PixelLM owns no other unmanaged resource.
    #endregion

    #region IReferringSegmentation Implementation
    // NumClasses, InputHeight, InputWidth, IsOnnxMode, Segment, MaxTextLength (512),
    // SupportsConversation (false) and SupportsVideoInput (false) all come from the base;
    // only the model-specific members remain.

    /// <summary>
    /// Segments what <paramref name="expression"/> refers to: the LLM reads the image and the request, and the codebook
    /// tokens' states prompt the pixel decoder.
    /// </summary>
    public override ReferringSegmentationResult<T> SegmentFromExpression(Tensor<T> image, string expression)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (expression is null) throw new ArgumentNullException(nameof(expression));
        if (!_useNativeMode) return base.SegmentFromExpression(image, expression);
        var batched = SingleImageBatch(image);
        var logits = InferNative(() => MaskLogits(batched, new[] { expression }));
        return BuildResult(Engine, NumOps, RemoveBatchDimension(logits), _maskThreshold, expression);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Overrides the public method rather than the base's SupportsConversation-gated
    /// SegmentFromConversationInternal hook: PixelLM reports SupportsConversation = false yet has
    /// always concatenated the history and answered, and re-parenting must not change that.
    /// </remarks>
    public override ReferringSegmentationResult<T> SegmentFromConversation(
        Tensor<T> image, IReadOnlyList<(string Role, string Message)> conversationHistory, string currentQuery)
    {
        var context = string.Join(" ", conversationHistory.Select(c => c.Message));
        var fullQuery = string.IsNullOrEmpty(context) ? currentQuery : $"{context} {currentQuery}";
        return SegmentFromExpression(image, fullQuery);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Overrides the public method rather than the base's SupportsVideoInput-gated
    /// SegmentVideoFromExpressionInternal hook, for the same reason as SegmentFromConversation.
    /// </remarks>
    public override List<ReferringSegmentationResult<T>> SegmentVideoFromExpression(Tensor<T> frames, string expression)
    {
        return SegmentEachFrame(frames, expression);
    }
    #endregion
}
