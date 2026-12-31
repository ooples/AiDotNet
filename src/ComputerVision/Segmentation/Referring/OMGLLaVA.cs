using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.VisionLanguage.Interfaces;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.Referring;

/// <summary>
/// OMG-LLaVA: Bridging Image-Level, Object-Level, and Pixel-Level understanding.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Unified visual perception and understanding. Object-level and pixel-level reasoning.
///
/// Common use cases:
/// - Unified visual perception and understanding
/// - Object-level and pixel-level reasoning
/// - Visual question answering with segmentation
/// - Multi-granularity visual understanding
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Universal segmentation model (Mask2Former) + LLM (LLaVA)
/// - Bridges perception (segmentation) and understanding (reasoning)
/// - Object-level queries from segmentation feed into LLM
/// - Pixel-level grounding from LLM responses
/// </para>
/// <para>
/// <b>Reference:</b> Zhang et al., "OMG-LLaVA: Bridging Image-Level, Object-Level, Pixel-Level Reasoning and Understanding", NeurIPS 2024.
/// </para>
/// <para>
/// <b>Architecture:</b> the native model builds the official lxtGH/OMG-Seg OMG-LLaVA (<c>omg_llava_7b_finetune_8gpus.py</c>):
/// OMG-Seg as the frozen universal perception module (CLIP ConvNeXt-L at 1024x1024, MSDeformAttn pixel decoder,
/// 9-layer masked-attention decoder with 300 queries, CLIP-space classifier); the perception prior embedding (each
/// pixel's softmax over the queries' score-smoothed masks mixes their query features and positions) concatenated to the
/// pixel-shuffled last ConvNeXt stage as 256 pixel tokens; one object token per query that wins a pixel, after a
/// separator; the visual projector (two 2-layer GELU MLPs and <c>query_proj</c>); InternLM2-chat-7B with LoRA (r 512,
/// alpha 256) on every linear projection, its token table and output head unfrozen; and the text-to-vision projector
/// mapping the <c>[SEG]</c> token's last hidden state to a query and query position that OMG-Seg's frozen decoder turns
/// into the mask. Each name of <see cref="TextQueriedSegmentationOptions.ClassNames"/> is asked for with the
/// referring-segmentation prompt ("Please segment {name} in this image." answered "It is [SEG]."), giving one mask
/// channel per name. It trains with OMG-LLaVA's mask loss (BCE weight 2.0, Dice 0.5) unless a loss function is given.
/// Differences from the reference: the LLM is full precision rather than 4-bit NF4; the next-token loss is not part of
/// the training objective (only masks are supervised); OMG-Seg's class embeddings are the supplied text encoder's
/// embeddings of <see cref="OMGLLaVAOptions.PerceptionClassNames"/> (CLIP's text tower in the paper); OMG-Seg's interactive prompt modules (point, box and mask
/// prompts) and the CLIP head's open-vocabulary re-scoring are not built; and without
/// <see cref="OMGLLaVAOptions.TokenizerPath"/> or <see cref="OMGLLaVAOptions.TokenizerModel"/> the prompts are
/// tokenized as InternLM2's byte pieces. In ONNX mode the <c>textEncoder</c> also classifies the model's pixel embeddings.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an OMG-LLaVA model for multi-granularity visual understanding
/// // Any CLIP-style ITextEncoder supplies the text embeddings, e.g. a CLIP model from VisionLanguage.Encoders.
/// var clipModel = new OpenCLIP&lt;double&gt;(new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512));
/// ITextEncoder&lt;double&gt; textEncoder = clipModel;
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.BinaryClassification,
///     inputHeight: 1024, inputWidth: 1024, inputDepth: 3, outputSize: 1);
/// var model = new OMGLLaVA&lt;double&gt;(architecture, textEncoder,
///     options: new OMGLLaVAOptions { NumClasses = 1, TokenizerPath = "tokenizer.model" });
///
/// // Or load a pre-trained ONNX model for visual question answering with segmentation
/// var onnxModel = new OMGLLaVA&lt;double&gt;(architecture, "omgllava.onnx", textEncoder, options: null);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.Multimodal)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("OMG-LLaVA: Bridging Image-Level, Object-Level, Pixel-Level Reasoning and Understanding", "https://arxiv.org/abs/2406.19389", Year = 2024, Authors = "Zhang et al.")]
public partial class OMGLLaVA<T> : Common.ReferringSegmentationBase<T>
{
    private readonly OMGLLaVAOptions _options;

    // Only OMGLLaVA's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from ReferringSegmentationBase -> SegmentationModelBase.
    private OMGLLaVANetwork<T>? _network;
    private SentencePieceModel? _tokenizer;
    private bool _tokenizerResolved;
    private HashSet<Tensor<T>>? _trainable;
    private HashSet<ILayer<T>>? _trainableLayers;

    // SupportsTraining, NumClasses, InputHeight, InputWidth, IsOnnxMode and MaxTextLength (512)
    // are all inherited and say exactly the same thing.
    internal bool UseNativeMode => _useNativeMode;

    /// <summary>OMG-Seg, the LLM and the projectors.</summary>
    internal OMGLLaVANetwork<T> Network => _network ?? throw new InvalidOperationException("OMG-LLaVA has no native network in ONNX mode.");

    /// <summary>
    /// Initializes OMG-LLaVA in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">A CLIP-style text encoder, used to classify an ONNX model's pixel embeddings.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function (default: OMG-LLaVA's mask loss, BCE 2.0 + Dice 0.5).</param>
    /// <param name="options">Optional model options.</param>
    public OMGLLaVA(NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        OMGLLaVAOptions? options = null)
        // The base resolves height/width/channels/numClasses/native-mode from the architecture and
        // defaults `optimizer` lazily via CreateDefaultOptimizer(), so null is passed straight through.
        : base(architecture, optimizer, lossFunction ?? MaskLoss(), textEncoder, Validated(options ??= new OMGLLaVAOptions()))
    {
        _options = options; Options = _options;
        if (architecture.InputHeight <= 0) _height = _options.ImageSize;
        if (architecture.InputWidth <= 0) _width = _options.ImageSize;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes OMG-LLaVA in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="textEncoder">A CLIP-style text encoder that classifies the ONNX model's pixel embeddings.</param>
    /// <param name="options">Optional model options.</param>
    public OMGLLaVA(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ITextEncoder<T> textEncoder,
        OMGLLaVAOptions? options)
        // The base validates the path, sets ONNX mode, resolves the input geometry and opens the
        // InferenceSession.
        : base(architecture, onnxModelPath, textEncoder, Validated(options ??= new OMGLLaVAOptions()), maxTextLength: 512)
    {
        _options = options; Options = _options;
        if (architecture.InputHeight <= 0) _height = _options.ImageSize;
        if (architecture.InputWidth <= 0) _width = _options.ImageSize;
        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options (such as an IgnoreIndex this model
    // cannot honour) fail before the layers are built or the ONNX session opens.
    private static OMGLLaVAOptions Validated(OMGLLaVAOptions options)
    {
        options.Validate();
        return options;
    }

    /// <summary>OMG-LLaVA's mask loss: <c>5 x 0.4</c> BCE and <c>5 x 0.1</c> Dice (omg_llava.py).</summary>
    private static ILossFunction<T> MaskLoss() => new CompositeLossWithLogits<T>(
        (new BinaryCrossEntropyLoss<T>(), 2.0),
        (new DiceLoss<T>(), 0.5));

    /// <summary>The network configuration the options describe; the paper's 7B model with the default options.</summary>
    /// <param name="o">The options.</param>
    /// <param name="textDim">The text encoder's width, the space OMG-Seg classifies in (ConvNeXt-L CLIP: 768).</param>
    internal static OMGLLaVAConfiguration Configuration(OMGLLaVAOptions o, int textDim = 768) => new()
    {
        ImageSize = o.ImageSize,
        Seg = new Common.Mask2FormerNetworkConfiguration
        {
            Backbone = Common.MultiScaleBackboneConfiguration.ConvNeXt(o.SegBackboneWidth, (int[])o.SegBackboneDepths.Clone()),
            Dim = o.SegHiddenDimension,
            Queries = o.SegQueries,
            DecoderLayers = o.SegDecoderLayers,
            FeedForward = o.SegFeedForwardDimension,
            EncoderLayers = o.SegPixelDecoderLayers,
            EncoderFeedForward = o.SegPixelDecoderFeedForwardDimension,
            Classes = o.PerceptionClasses,
            LinearClassHead = false,
            InputProjectionBias = false,
        },
        TextDim = textDim,
        Llm = new LlamaConfiguration
        {
            VocabSize = o.LlmVocabSize,
            Hidden = o.LlmHidden,
            Layers = o.LlmLayers,
            Heads = o.LlmHeads,
            KeyValueHeads = o.LlmKeyValueHeads,
            Intermediate = o.LlmIntermediate,
            RopeTheta = o.LlmRopeTheta,
            LoraRank = o.LoraRank,
            LoraAlpha = o.LoraAlpha,
            LoraDropout = o.LoraDropout,
            LoraTargets = LlamaLoraTargets.All,
            FusedLora = true,
            FusedGateUpLora = false,
        },
        SegTokenId = o.LlmVocabSize - 4,
        ImStartId = o.LlmVocabSize - 5,
        ImEndId = o.LlmVocabSize - 6,
    };

    /// <inheritdoc />
    /// <remarks>In native mode the network's own <c>projector_text2vision</c> projects the segmentation token, so only the
    /// ONNX path, which scores the graph's pixel embeddings, uses the shared projection.</remarks>
    protected override bool UsesSharedSegProjection => !_useNativeMode;

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? Forward(input) : ClassifyPixels(PredictOnnx(input));

    /// <summary>One <c>[SEG]</c> mask-logit channel per class name, at the input resolution.</summary>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4; if (!hasBatch) input = AddBatchDimension(input);
        var logits = MaskLogits(input, _options.ResolveClassNames());
        return hasBatch ? logits : RemoveBatchDimension(logits);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    public override Tensor<T> ForwardGpu(Tensor<T> input) => Forward(input);

    private Tensor<T> MaskLogits(Tensor<T> images, IReadOnlyList<string> expressions)
    {
        var network = Network;
        int h = images.Shape[2], w = images.Shape[3], side = network.Configuration.ImageSize;
        // OMG-LLaVA resizes the image to its 1024 side; the masks come back at the mask features, then the image's size.
        var resized = h == side && w == side ? images : Engine.Interpolate(images, new[] { side, side }, InterpolateMode.Bilinear, false);
        var perception = network.Perceive(resized);
        var masks = new Tensor<T>[expressions.Count];
        for (int k = 0; k < expressions.Count; k++)
        {
            var (before, after) = Prompt(expressions[k]);
            var low = network.SegmentationMask(perception, before, after);
            masks[k] = Engine.Interpolate(low, new[] { h, w }, InterpolateMode.Bilinear, false);
        }
        return masks.Length == 1 ? masks[0] : Engine.TensorConcatenate(masks, 1);
    }

    private int[] Encode(string text)
    {
        if (!_tokenizerResolved)
        {
            var data = _options.TokenizerModel ?? (_options.TokenizerPath is { Length: > 0 } path ? File.ReadAllBytes(path) : null);
            _tokenizer = data is null ? null : new SentencePieceModel(data);
            _tokenizerResolved = true;
        }
        // Without the SentencePiece model, InternLM2's byte-fallback pieces <0x00>..<0xFF> (ids 3..258).
        return _tokenizer?.Encode(text) ?? System.Text.Encoding.UTF8.GetBytes(text).Select(b => 3 + b).ToArray();
    }

    /// <summary>
    /// The InternLM2-chat prompt around the image tokens: <c>&lt;s&gt;&lt;|im_start|&gt;user\n</c>, the image, then
    /// <c>\nPlease segment {name} in this image.&lt;|im_end|&gt;\n&lt;|im_start|&gt;assistant\nIt is [SEG]</c>.
    /// </summary>
    private (int[] Before, int[] After) Prompt(string expression)
    {
        var c = Network.Configuration;
        var before = new[] { 1, c.ImStartId }.Concat(Encode("user\n")).ToArray();
        var after = Encode($"\nPlease segment {expression} in this image.").Concat(new[] { c.ImEndId }).Concat(Encode("\n"))
            .Concat(new[] { c.ImStartId }).Concat(Encode("assistant\nIt is ")).Concat(new[] { c.SegTokenId }).ToArray();
        return (before, after);
    }

    /// <summary>Fine-tuning trains the projectors, the LoRA adapters and the LLM's token table and output head.</summary>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> candidates)
    {
        if (_network is null) return candidates;
        _trainable ??= new HashSet<Tensor<T>>(
            AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(_network.TrainableLayers().Cast<ILayer<T>>().ToList(), -1),
            TensorReferenceComparer<Tensor<T>>.Instance);
        var selected = candidates.Where(_trainable.Contains).ToList();
        if (selected.Count == 0 && candidates.Count > 0)
        {
            // Deserialization / parameter restoration can replace layer weight tensor instances; refresh the reference cache.
            _trainable = new HashSet<Tensor<T>>(
                AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(_network.TrainableLayers().Cast<ILayer<T>>().ToList(), -1),
                TensorReferenceComparer<Tensor<T>>.Instance);
            selected = candidates.Where(_trainable.Contains).ToList();
        }
        return selected;
    }

    /// <inheritdoc />
    protected override AiDotNet.Models.Parameters.ParameterSlotRole ResolveLayerParameterRole(int layerIndex,
        AiDotNet.Models.Parameters.ParameterSlotRole declared)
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

    /// <summary>Registers OMG-Seg's deformable encoder layers, which are parameter modules rather than layers.</summary>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent("omgllava-pixel-decoder-encoder", new DelegatingCvParameterModule<T>(EncoderParameterSources));
    }

    private IEnumerable<AiDotNet.Interfaces.IParameterSource<T>?> EncoderParameterSources()
        => _network is null
            ? Enumerable.Empty<AiDotNet.Interfaces.IParameterSource<T>?>()
            : _network.Seg.Image.PixelDecoder.EncoderLayers;

    /// <inheritdoc />
    protected override void ResolveLazyLayerShapes()
    {
        if (_network is null) { base.ResolveLazyLayerShapes(); return; }
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using (InferenceMode.Enter())
        {
            MaskLogits(new Tensor<T>(new[] { 1, _channels, _height, _width }), new[] { "object" });
        }
    }

    /// <summary>OMG-Seg's class embeddings are model state: they come from the text encoder, not from the weights.</summary>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareDoubleVector("OMGLLaVANetwork.ClassEmbeddings",
            () => _network is null ? null : new Vector<double>(_network.Seg.ClassEmbeddings.Cast<double>().ToArray()),
            value =>
            {
                if (value is null) return;
                // Fitted state: owned storage, never arena scratch.
                using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
                var seg = (_network ?? throw new InvalidOperationException("The saved model has a native OMG-LLaVA network but this instance has none.")).Seg;
                if (value.Length != seg.ClassEmbeddings.Length)
                    throw new InvalidOperationException($"The saved class embeddings hold {value.Length} values; this network needs {seg.ClassEmbeddings.Length}.");
                seg.ClassEmbeddings = new Tensor<double>(value.ToArray(), seg.ClassEmbeddings.Shape.ToArray()).Cast<T>();
            });
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => _network is null ? base.GetNamedLayerActivations(input) : ObservedLayerActivations(input.Rank == 4 ? input : AddBatchDimension(input));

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

    /// <summary>Builds OMG-Seg, the LLM and the projectors.</summary>
    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("OMG-LLaVA builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        var random = Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42);
        _network = new OMGLLaVANetwork<T>(Engine, layers, Configuration(_options, _textEncoder.TextEmbeddingDimension), random);
        _network.Initialize(random);
        // OMG-Seg's classifier compares with the text encoder's embeddings of the perception class names.
        var names = _options.PerceptionClassNames ?? Enumerable.Range(0, _options.PerceptionClasses).Select(i => $"class {i}").ToArray();
        if (names.Length != _options.PerceptionClasses)
            throw new ArgumentException($"PerceptionClassNames has {names.Length} names but PerceptionClasses is {_options.PerceptionClasses}.");
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            _network.Seg.SetClassTextEmbeddings(Common.TextEmbeddingClassifier.EncodeNormalized(_textEncoder, names));
        Layers.AddRange(layers);
        _encoderLayerEnd = _network.SegLayers.Count;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "OMGLLaVA" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };
    // Dispose is inherited: SegmentationModelBase already disposes _onnxSession and latches
    // _disposed, and OMGLLaVA owns no other unmanaged resource.

    // NumClasses, InputHeight, InputWidth, IsOnnxMode, Segment, MaxTextLength (512) and
    // SupportsVideoInput (false) all come from the base; only the model-specific members remain.

    /// <inheritdoc />
    public override bool SupportsConversation => true;

    /// <summary>Segments the referred object: the <c>[SEG]</c> mask of OMG-LLaVA's referring prompt.</summary>
    public override ReferringSegmentationResult<T> SegmentFromExpression(Tensor<T> image, string expression)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (expression is null) throw new ArgumentNullException(nameof(expression));
        if (!_useNativeMode) return base.SegmentFromExpression(image, expression);
        var batched = image.Rank == 4 ? image : AddBatchDimension(image);
        Tensor<T> logits;
        // Inference runs in evaluation mode (no LoRA dropout), as Predict does, and restores the caller's mode.
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using (InferenceMode.Enter())
                logits = MaskLogits(batched, new[] { expression });
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
        return BuildResult(Engine, NumOps, RemoveBatchDimension(logits), _maskThreshold, expression);
    }

    /// <inheritdoc />
    public override ReferringSegmentationResult<T> SegmentFromConversation(
        Tensor<T> image, IReadOnlyList<(string Role, string Message)> conversationHistory, string currentQuery)
    {
        var context = string.Join(" ", conversationHistory.Select(c => c.Message));
        var fullQuery = string.IsNullOrEmpty(context) ? currentQuery : $"{context} {currentQuery}";
        return SegmentFromExpression(image, fullQuery);
    }

    /// <inheritdoc />
    public override List<ReferringSegmentationResult<T>> SegmentVideoFromExpression(Tensor<T> frames, string expression)
    {
        return SegmentEachFrame(frames, expression);
    }
}
