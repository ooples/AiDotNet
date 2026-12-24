using System.IO;
using AiDotNet.ComputerVision.Segmentation.Foundation;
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
/// LISA: Reasoning Segmentation via Large Language Model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Reasoning-based segmentation from complex text queries. Implicit referring segmentation.
///
/// Common use cases:
/// - Reasoning-based segmentation from complex text queries
/// - Implicit referring segmentation
/// - Conversational image segmentation
/// - World-knowledge-powered segmentation
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Large Language Model (LLaVA) + SAM mask decoder
/// - Embedding-as-mask paradigm: LLM output tokens control SAM
/// - Handles complex reasoning queries (not just simple references)
/// - End-to-end trainable with LoRA fine-tuning
/// </para>
/// <para>
/// <b>Reference:</b> Lai et al., "LISA: Reasoning Segmentation via Large Language Model", CVPR 2024.
/// </para>
/// <para>
/// <b>Architecture</b> (dvlab-research/LISA, LISA-7B-v1): LLaVA-Lightning-7B-v1-1, that is the frozen CLIP ViT-L/14
/// tower at 224 (16x16 patches, hidden state -2), a linear <c>mm_projector</c> and LLaMA-7B (32,004 tokens) with LoRA
/// r 8 on q_proj and v_proj; the last hidden state that predicts <c>[SEG]</c> goes through <c>text_hidden_fcs</c>
/// (Linear(4096, 4096)-ReLU-Linear(4096, 256)) and prompts SAM ViT-H's prompt encoder and mask decoder (see
/// <see cref="LisaNetwork{T}"/>). <see cref="SegmentFromExpression"/> runs the LLM on LISA's validation prompt
/// (LLaVA v1 with <c>&lt;im_start&gt;</c>/<c>&lt;im_end&gt;</c>, "What is ... in this image? Please output segmentation
/// mask." answered "[SEG].") and returns SAM's mask; <see cref="NeuralNetworkBase{T}.Predict"/> does so for every class
/// name and returns one mask logit map per class. Images are pixel values in 0..1. The text is tokenized with the
/// SentencePiece model of <see cref="LISAOptions.TokenizerPath"/> or <see cref="LISAOptions.TokenizerModel"/>, and as
/// LLaMA byte pieces otherwise. The <c>textEncoder</c> the constructors take only serves the base class's class-name
/// vocabulary; LISA's own path does not read it. The default loss is LISA's mask loss (2 x sigmoid BCE + 0.5 x Dice).
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a LISA model for reasoning-based segmentation from text queries
/// // Any CLIP-style ITextEncoder supplies the text embeddings, e.g. a CLIP model from VisionLanguage.Encoders.
/// // a CLIP-style model (OpenCLIP implements both ITextEncoder and IVisualEncoder)
/// var clipModel = new OpenCLIP&lt;double&gt;(new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512));
/// ITextEncoder&lt;double&gt; textEncoder = clipModel;
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.BinaryClassification,
///     inputHeight: 1024, inputWidth: 1024, inputDepth: 3, outputSize: 1);
/// var model = new LISA&lt;double&gt;(architecture, textEncoder);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new LISA&lt;double&gt;(architecture, textEncoder,
///     options: new LISAOptions { NumClasses = 1, DropRate = 0 });
///
/// // Or load a pre-trained ONNX model for conversational segmentation
/// var onnxModel = new LISA&lt;double&gt;(architecture, "lisa.onnx", textEncoder, options: null);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("LISA: Reasoning Segmentation via Large Language Model", "https://arxiv.org/abs/2308.00692", Year = 2024, Authors = "Lai et al.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 3e-4, Beta1 = 0.9, Beta2 = 0.95,
                WeightDecay = 0, WarmupSteps = 100,
                Source = "Lai et al. 2024, Sec. 4.1: AdamW optimizer with the learning rate and weight "
                        + "decay set to 0.0003 and 0, respectively, and WarmupDecayLR with 100 warmup "
                        + "iterations. Routing is handled by SegmentationModelBase.CreateDefaultOptimizer, "
                        + "which consults PaperOptimizerFactory itself.")]
public partial class LISA<T> : Common.ReferringSegmentationBase<T>
{
    private readonly LISAOptions _options;

    #region Fields
    // Only LISA's OWN state lives here. _height, _width, _channels, _numClasses, _useNativeMode, _onnxModelPath,
    // _onnxSession, _optimizer, _disposed and _encoderLayerEnd come from ReferringSegmentationBase -> SegmentationModelBase.
    private LisaNetwork<T>? _network;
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

    /// <summary>CLIP, the LLM, SAM and <c>text_hidden_fcs</c>.</summary>
    internal LisaNetwork<T> Network => _network ?? throw new InvalidOperationException("LISA has no native network in ONNX mode.");

    private LlmPromptTokenizer Tokenizer => _tokenizer ??= LlmPromptTokenizer.Create(_options.TokenizerPath, _options.TokenizerModel, bosId: 1, byteOffset: 3);
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes LISA in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">CLIP-style text encoder for the base class's class-name vocabulary; LISA's own path reads the text through its LLM.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: the paper's AdamW).</param>
    /// <param name="lossFunction">Loss function (default: LISA's mask loss, 2 x sigmoid BCE + 0.5 x Dice on the mask logits).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable LISA model.
    /// </para>
    /// </remarks>
    public LISA(NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        LISAOptions? options = null)
        // The base resolves height/width/channels/numClasses/native-mode from the architecture and
        // defaults `optimizer` lazily via CreateDefaultOptimizer(), so null is passed straight through.
        : base(architecture, optimizer, lossFunction ?? MaskLoss(), textEncoder, Validated(options ??= new LISAOptions()))
    {
        _options = options; Options = _options;
        // LISA's own fallback input geometry is SAM's 1024x1024, not the base's 512.
        if (architecture.InputHeight <= 0) _height = _options.SamImageSize;
        if (architecture.InputWidth <= 0) _width = _options.SamImageSize;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes LISA in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">CLIP-style text encoder for the base class's class-name vocabulary.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Model options, or <c>null</c> for the defaults.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained LISA from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public LISA(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ITextEncoder<T> textEncoder,
        LISAOptions? options)
        // The base validates the path, sets ONNX mode, resolves the input geometry and opens the
        // InferenceSession.
        : base(architecture, onnxModelPath, textEncoder, Validated(options ??= new LISAOptions()), maxTextLength: 512)
    {
        _options = options; Options = _options;
        if (architecture.InputHeight <= 0) _height = _options.SamImageSize;
        if (architecture.InputWidth <= 0) _width = _options.SamImageSize;
        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options (such as an IgnoreIndex this model
    // cannot honour) fail before the layers are built or the ONNX session opens.
    private static LISAOptions Validated(LISAOptions options)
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
    /// <summary>LISA's mask loss (<c>bce_loss_weight</c> 2.0, <c>dice_loss_weight</c> 0.5) on the mask logits; the LLM's
    /// text cross-entropy needs the answer tokens, which a mask target does not carry.</summary>
    private static ILossFunction<T> MaskLoss() => new CompositeLossWithLogits<T>(
        (new BinaryCrossEntropyLoss<T>(), 2.0),
        (new DiceLoss<T>(), 0.5));

    /// <summary>The network sizes the options describe.</summary>
    internal static LisaConfiguration Configuration(LISAOptions o) => new()
    {
        Clip = new ClipVisionConfiguration
        {
            ImageSize = o.ClipImageSize, PatchSize = o.ClipPatchSize, Hidden = o.ClipHidden, Layers = o.ClipLayers,
            Heads = o.ClipHeads, Intermediate = o.ClipIntermediate,
        },
        Llm = new LlamaConfiguration
        {
            VocabSize = o.LlmVocabSize, Hidden = o.LlmHidden, Layers = o.LlmLayers, Heads = o.LlmHeads, KeyValueHeads = o.LlmHeads,
            Intermediate = o.LlmIntermediate, RmsEpsilon = o.LlmRmsEpsilon, LoraRank = o.LoraRank, LoraAlpha = o.LoraAlpha, LoraDropout = o.LoraDropout,
        },
        Sam = SamConfiguration.For(Enums.SAMModelSize.ViTHuge) with
        {
            ImageSize = o.SamImageSize, EncoderDim = o.SamEncoderDim, EncoderDepth = o.SamEncoderDepth, EncoderHeads = o.SamEncoderHeads,
            GlobalAttention = (int[])o.SamGlobalAttentionBlocks.Clone(), OutChannels = o.SamPromptDimension, DecoderMlp = o.SamDecoderMlpDimension,
        },
        ProjectorDepth = 1,
    };

    /// <summary>
    /// The mask logits <c>[B, K, H, W]</c> of the K class names: each runs as a referring expression.
    /// </summary>
    protected override Tensor<T> Forward(Tensor<T> input) => Forward(input, null);

    // clip: the images already resized and normalized for CLIP, when the caller did that.
    private Tensor<T> Forward(Tensor<T> input, Tensor<T>? clip)
    {
        bool hasBatch = input.Rank == 4; if (!hasBatch) input = AddBatchDimension(input);
        var names = _options.ResolveClassNames();
        var perImage = new List<Tensor<T>>(input.Shape[0]);
        for (int b = 0; b < input.Shape[0]; b++)
        {
            var image = Engine.TensorSlice(input, new[] { b, 0, 0, 0 }, new[] { 1, input.Shape[1], input.Shape[2], input.Shape[3] });
            var ready = clip is null ? null : Engine.TensorSlice(clip, new[] { b, 0, 0, 0 }, new[] { 1, clip.Shape[1], clip.Shape[2], clip.Shape[3] });
            perImage.Add(MaskLogits(image, names.Select(QuestionIds).ToList(), ready));
        }
        var logits = perImage.Count == 1 ? perImage[0] : Engine.TensorConcatenate(perImage.ToArray(), 0);
        // A recorded reshape, so an unbatched output stays on the autodiff tape.
        return hasBatch ? logits : Engine.Reshape(logits, logits.Shape.ToArray().Skip(1).ToArray());
    }

    [Scratch]
    private bool _resizesInForward;

    /// <inheritdoc/>
    /// <remarks>Off only for a step that resizes images for CLIP inside its forward (gradient accumulation, for one): see
    /// <see cref="LisaNetwork{T}.ResizesForClip"/>. An ordinary step resizes them before its plan runs.</remarks>
    protected override bool SupportsFusedCompiledTraining => !_resizesInForward;

    /// <inheritdoc/>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        _resizesInForward = _useNativeMode && Network.ResizesForClip(input.Shape[input.Rank - 2], input.Shape[input.Rank - 1]);
    }

    /// <inheritdoc/>
    private protected override Tensor<T>? PrepareOnHost(Tensor<T> input)
    {
        if (!_useNativeMode || !Network.ResizesForClip(input.Shape[input.Rank - 2], input.Shape[input.Rank - 1])) return null;
        _resizesInForward = false;
        return Network.ClipInput(input.Rank == 4 ? input : AddBatchDimension(input));
    }

    /// <inheritdoc/>
    private protected override Tensor<T> ForwardPrepared(Tensor<T> input, Tensor<T> prepared) => Forward(input, prepared);

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    public override Tensor<T> ForwardGpu(Tensor<T> input) => Forward(input);

    /// <summary>The mask logits <c>[1, E, H, W]</c> of one image <c>[1, C, H, W]</c> for each prompt.</summary>
    private Tensor<T> MaskLogits(Tensor<T> image, IReadOnlyList<(int[] Before, int[] After)> prompts, Tensor<T>? clip = null)
    {
        var network = Network;
        int h = image.Shape[2], w = image.Shape[3];
        var tokens = network.ImageTokens(clip ?? network.ClipInput(image));
        var (samInput, inputH, inputW) = network.SamInput(image);
        var embedding = network.Sam.EncodeImage(samInput);
        var masks = new Tensor<T>[prompts.Count];
        for (int k = 0; k < prompts.Count; k++)
        {
            var seg = network.SegEmbedding(prompts[k].Before, tokens, prompts[k].After);
            masks[k] = network.DecodeMask(seg, embedding, inputH, inputW, h, w);
        }
        return masks.Length == 1 ? masks[0] : Engine.TensorConcatenate(masks, 1);
    }

    /// <summary>
    /// LISA's validation prompt (LLaVA v1 with <c>&lt;im_start&gt;</c> and <c>&lt;im_end&gt;</c>, the last ids but one and two):
    /// the ids before the image tokens and the ids after them, the answer "[SEG]." included.
    /// </summary>
    private (int[] Before, int[] After) QuestionIds(string expression)
    {
        const string system = "A chat between a curious human and an artificial intelligence assistant. "
            + "The assistant gives helpful, detailed, and polite answers to the human's questions.";
        int vocabulary = _options.LlmVocabSize, imageStart = vocabulary - 3, imageEnd = vocabulary - 2, seg = vocabulary - 1;
        var before = Tokenizer.Encode(system + " USER: ", withBos: true).Concat(new[] { imageStart }).ToArray();
        var question = Tokenizer.Encode($"\nWhat is {expression} in this image? Please output segmentation mask. ASSISTANT:", withBos: false);
        var after = new[] { imageEnd }.Concat(question).Concat(new[] { seg }).Concat(Tokenizer.Encode(".", withBos: false)).ToArray();
        return (before, after);
    }

    /// <summary>Only the modules LISA's training updates (<see cref="LisaNetwork{T}.TrainableLayers"/>).</summary>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> candidates)
    {
        _trainable ??= new HashSet<Tensor<T>>(AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(Network.TrainableLayers().ToList()),
            TensorReferenceComparer<Tensor<T>>.Instance);
        return candidates.Where(_trainable.Contains).ToList();
    }

    /// <summary>The frozen modules (CLIP, the projector, the LLM's base weights, SAM's image and prompt encoders) are frozen parameters of the model.</summary>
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
    /// <remarks>Adds SAM's prompt-encoder Fourier matrix, which is not a layer parameter.</remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        SamNetwork<T>.DeclareFourierMatrix(state, () => _network?.Sam);
    }

    /// <inheritdoc />
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    /// <inheritdoc />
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
    /// Builds LISA's network: CLIP, the projector, the LLM, SAM and <c>text_hidden_fcs</c>.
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
            throw new NotSupportedException("LISA builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new LisaNetwork<T>(Engine, layers, Configuration(_options));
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
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "LISA" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };
    // Dispose is inherited: SegmentationModelBase already disposes _onnxSession and latches
    // _disposed, and LISA owns no other unmanaged resource.
    #endregion

    #region IReferringSegmentation Implementation
    // NumClasses, InputHeight, InputWidth, IsOnnxMode, Segment, MaxTextLength (512) and
    // SupportsVideoInput (false) all come from the base; only the model-specific members remain.

    /// <inheritdoc/>
    public override bool SupportsConversation => true;

    /// <summary>
    /// Segments what <paramref name="expression"/> refers to: the LLM reads the image and the request, and its
    /// <c>[SEG]</c> state prompts SAM.
    /// </summary>
    public override ReferringSegmentationResult<T> SegmentFromExpression(Tensor<T> image, string expression)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (expression is null) throw new ArgumentNullException(nameof(expression));
        if (!_useNativeMode) return base.SegmentFromExpression(image, expression);
        var batched = SingleImageBatch(image);
        var logits = InferNative(() => MaskLogits(batched, new[] { QuestionIds(expression) }));
        return BuildResult(Engine, NumOps, RemoveBatchDimension(logits), _maskThreshold, expression);
    }

    /// <inheritdoc/>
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
    /// SegmentVideoFromExpressionInternal hook: LISA reports SupportsVideoInput = false yet has
    /// always returned real per-frame results here, and re-parenting must not change that.
    /// </remarks>
    public override List<ReferringSegmentationResult<T>> SegmentVideoFromExpression(Tensor<T> frames, string expression)
    {
        return SegmentEachFrame(frames, expression);
    }
    #endregion
}
