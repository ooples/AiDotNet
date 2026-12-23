using AiDotNet.LearningRateSchedulers;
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
/// Video-LISA: Language-instructed video segmentation with reasoning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Language-instructed video segmentation. Temporal reasoning in video segmentation.
///
/// Common use cases:
/// - Language-instructed video segmentation
/// - Temporal reasoning in video segmentation
/// - Referring video object segmentation
/// - Conversational video understanding
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Extends LISA to video with sparse token memory
/// - Sparse Dense Sampling for temporal video understanding
/// - One-Token-Seg-All: single token triggers multi-frame masks
/// - Handles temporal reasoning queries in video
/// </para>
/// <para>
/// <b>Reference:</b> Bai et al., "One Token to Seg Them All: Language Instructed Reasoning Segmentation in Videos", NeurIPS 2024.
/// </para>
/// <para>
/// <b>Architecture</b> (showlab/VideoLISA, VideoLISA-3.8B): LISA's network (see <see cref="LisaNetwork{T}"/>) on
/// LLaVA-Phi-3-mini: the frozen CLIP ViT-L/14 tower at 336 (24x24 patches, hidden state -2), the two-layer GELU
/// <c>mm_projector</c>, Phi-3-mini (32 layers, width 3072, 32,039 tokens) with LoRA r 8 on its fused <c>qkv_proj</c>,
/// <c>text_hidden_fcs</c> (Linear(3072, 3072)-ReLU-Linear(3072, 256)) and SAM ViT-H. Sparse Dense Sampling: the LLM reads
/// <see cref="VideoLISAOptions.SparseFrames"/> uniformly sampled frames, each pooled to its mean token, followed by every
/// token of <see cref="VideoLISAOptions.DenseFrames"/> of them; One-Token-Seg-All: the one <c>[SEG]</c> embedding prompts
/// SAM on every frame. Prompts are Phi-3's chat template (the official evaluation's "Please segment the ... in this
/// scene." for class names and "... Please output the segmentation masks." for expressions, answered "Sure, [SEG].").
/// <see cref="NeuralNetworkBase{T}.Predict"/> treats each image as a one-frame video, as the official code does; images
/// are pixel values in 0..1 and the default loss is the mask loss (2 x sigmoid BCE + 0.5 x Dice).
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Video-LISA model for language-instructed video segmentation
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
/// var model = new VideoLISA&lt;double&gt;(architecture, textEncoder);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new VideoLISA&lt;double&gt;(architecture, textEncoder,
///     options: new VideoLISAOptions { NumClasses = 1, DropRate = 0 });
///
/// // Or load a pre-trained ONNX model for temporal reasoning segmentation
/// var onnxModel = new VideoLISA&lt;double&gt;(architecture, "videolisa.onnx", textEncoder, options: null);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelTask(ModelTask.Tracking)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("One Token to Seg Them All: Language Instructed Reasoning Segmentation in Videos", "https://arxiv.org/abs/2409.19603", Year = 2024, Authors = "Zechen Bai, Tong He, Haiyang Mei, Pichao Wang, Ziteng Gao, Joya Chen, Lei Liu, Zheng Zhang, Mike Zheng Shou")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 0.0003, WeightDecay = 0,
                Source = "Bai et al. 2024, Sec. 4: AdamW with the learning rate and weight decay set to "
                        + "0.0003 and 0 respectively. The zero weight decay is the paper value, not an "
                        + "omission.")]
public partial class VideoLISA<T> : Common.ReferringSegmentationBase<T>
{
    /// <inheritdoc />
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => SpatialStrideContract(inputRank, 1);

    /// <summary>The ids at the end of the vocabulary that are not LLaMA's: Phi-3's 38 added tokens (32,000-32,037) and <c>[SEG]</c>.</summary>
    internal const int AddedTokens = 39;

    private readonly VideoLISAOptions _options;

    #region Fields
    // Only VideoLISA's OWN state lives here; the rest comes from ReferringSegmentationBase -> SegmentationModelBase.
    private LisaNetwork<T>? _network;
    private LlmPromptTokenizer? _tokenizer;
    private HashSet<Tensor<T>>? _trainable;
    private HashSet<ILayer<T>>? _trainableLayers;
    #endregion

    #region Properties
    // SupportsTraining, NumClasses and MaxTextLength are inherited.
    internal bool UseNativeMode => _useNativeMode;

    /// <inheritdoc />
    /// <remarks>In native mode the network's own <c>text_hidden_fcs</c> projects the segmentation token, so only the
    /// ONNX path, which scores the graph's pixel embeddings, uses the shared projection.</remarks>
    protected override bool UsesSharedSegProjection => !_useNativeMode;

    /// <summary>CLIP, Phi-3, SAM and <c>text_hidden_fcs</c>.</summary>
    internal LisaNetwork<T> Network => _network ?? throw new InvalidOperationException("VideoLISA has no native network in ONNX mode.");

    private LlmPromptTokenizer Tokenizer => _tokenizer ??= LlmPromptTokenizer.Create(_options.TokenizerPath, _options.TokenizerModel, bosId: 1, byteOffset: 3);

    /// <inheritdoc/>
    public override bool SupportsConversation => true;

    /// <inheritdoc/>
    public override bool SupportsVideoInput => true;
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes VideoLISA in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">CLIP-style text encoder for the base class's class-name vocabulary; VideoLISA's own path reads the text through its LLM.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function (default: the mask loss, 2 x sigmoid BCE + 0.5 x Dice on the mask logits).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable VideoLISA model.
    /// </para>
    /// </remarks>
    public VideoLISA(NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        VideoLISAOptions? options = null)
        // `optimizer` is passed straight through INCLUDING null: the base resolves it lazily through
        // CreateDefaultOptimizer() below.
        : base(architecture, optimizer, lossFunction ?? MaskLoss(), textEncoder, Validated(options ??= new VideoLISAOptions()))
    {
        _options = new VideoLISAOptions(options);
        Options = _options;
        if (architecture.InputHeight <= 0) _height = _options.SamImageSize;
        if (architecture.InputWidth <= 0) _width = _options.SamImageSize;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes VideoLISA in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">CLIP-style text encoder for the base class's class-name vocabulary.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Model options, or <c>null</c> for the defaults.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained VideoLISA from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public VideoLISA(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ITextEncoder<T> textEncoder,
        VideoLISAOptions? options)
        : base(architecture, onnxModelPath, textEncoder, Validated(options ??= new VideoLISAOptions()), maxTextLength: 512)
    {
        _options = new VideoLISAOptions(options);
        Options = _options;
        if (architecture.InputHeight <= 0) _height = _options.SamImageSize;
        if (architecture.InputWidth <= 0) _width = _options.SamImageSize;
        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options (such as an IgnoreIndex this model
    // cannot honour) fail before the layers are built or the ONNX session opens.
    private static VideoLISAOptions Validated(VideoLISAOptions options)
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
    /// <summary>The mask loss of <c>train_joint.py</c> (<c>bce_loss_weight</c> 2.0, <c>dice_loss_weight</c> 0.5) on the mask logits.</summary>
    private static ILossFunction<T> MaskLoss() => new CompositeLossWithLogits<T>(
        (new BinaryCrossEntropyLoss<T>(), 2.0),
        (new DiceLoss<T>(), 0.5));

    /// <summary>The network sizes the options describe: LISA's, with LLaVA-Phi-3's two-layer projector and peft's
    /// LoRA on Phi-3's fused <c>qkv_proj</c> (the <c>v_proj</c> target matches it).</summary>
    internal static LisaConfiguration Configuration(VideoLISAOptions o)
    {
        var lisa = LISA<T>.Configuration(o);
        return lisa with
        {
            Llm = lisa.Llm with { FusedLora = true, LoraTargets = LlamaLoraTargets.Query | LlamaLoraTargets.Key | LlamaLoraTargets.Value },
            ProjectorDepth = 2,
        };
    }

    /// <summary>
    /// The mask logits <c>[B, K, H, W]</c> of the K class names, each image a one-frame video.
    /// </summary>
    protected override Tensor<T> Forward(Tensor<T> input) => Forward(input, null);

    // clip: the images already resized and normalized for CLIP, when the caller did that.
    private Tensor<T> Forward(Tensor<T> input, Tensor<T>? clip)
    {
        bool hasBatch = input.Rank == 4; if (!hasBatch) input = Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] });
        var prompts = _options.ResolveClassNames().Select(name => PromptIds($"Please segment the {name.ToLowerInvariant()} in this scene.")).ToList();
        var perImage = new List<Tensor<T>>(input.Shape[0]);
        for (int b = 0; b < input.Shape[0]; b++)
        {
            var image = Engine.TensorSlice(input, new[] { b, 0, 0, 0 }, new[] { 1, input.Shape[1], input.Shape[2], input.Shape[3] });
            var visual = VisualTokens(image, clip is null ? null : Engine.TensorSlice(clip, new[] { b, 0, 0, 0 }, new[] { 1, clip.Shape[1], clip.Shape[2], clip.Shape[3] }));
            // SAM encodes the image once; each class prompt only decodes its own [SEG] embedding.
            var encoded = EncodeFrames(image);
            var masks = prompts.Select(p => SegmentFrames(encoded, Network.SegEmbedding(p.Before, visual, p.After), image.Shape[2], image.Shape[3])).ToArray();
            perImage.Add(masks.Length == 1 ? masks[0] : Engine.TensorConcatenate(masks, 1));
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

    /// <summary>
    /// The LLM's visual tokens <c>[1, S + D·Patches, H]</c> of frames <c>[F, C, H, W]</c>: the official sparse frame
    /// indices, each sampled frame's CLIP tokens, then Sparse Dense Sampling.
    /// </summary>
    private Tensor<T> VisualTokens(Tensor<T> frames, Tensor<T>? clip = null)
    {
        var network = Network;
        var sparse = LisaNetwork<T>.SparseIndices(frames.Shape[0], _options.SparseFrames);
        var unique = sparse.Distinct().ToArray();
        clip ??= network.ClipInput(unique.Length == frames.Shape[0] && unique.SequenceEqual(Enumerable.Range(0, frames.Shape[0]))
            ? frames
            : Engine.TensorIndexSelect(frames, new Tensor<int>(new[] { unique.Length }, new Vector<int>(unique)), 0));
        var tokens = network.ImageTokens(clip);                                                        // [U, n, H]
        var position = sparse.Select(i => Array.IndexOf(unique, i)).ToArray();
        var frameTokens = Engine.TensorIndexSelect(tokens, new Tensor<int>(new[] { position.Length }, new Vector<int>(position)), 0);
        return network.VideoTokens(frameTokens, LisaNetwork<T>.DenseIndices(_options.SparseFrames, _options.DenseFrames));
    }

    /// <summary>SAM's image embedding and resized side of every frame <c>[F, C, H, W]</c>.</summary>
    private (Tensor<T> Embedding, int InputH, int InputW)[] EncodeFrames(Tensor<T> frames)
    {
        var network = Network;
        int h = frames.Shape[2], w = frames.Shape[3];
        var encoded = new (Tensor<T> Embedding, int InputH, int InputW)[frames.Shape[0]];
        for (int f = 0; f < encoded.Length; f++)
        {
            var frame = Engine.TensorSlice(frames, new[] { f, 0, 0, 0 }, new[] { 1, frames.Shape[1], h, w });
            var (samInput, inputH, inputW) = network.SamInput(frame);
            encoded[f] = (network.Sam.EncodeImage(samInput), inputH, inputW);
        }
        return encoded;
    }

    /// <summary>One-Token-Seg-All: the mask logits <c>[F, 1, H, W]</c> of every encoded frame (frames <c>H x W</c>) for
    /// one <c>[SEG]</c> embedding.</summary>
    private Tensor<T> SegmentFrames((Tensor<T> Embedding, int InputH, int InputW)[] encoded, Tensor<T> seg, int h, int w)
    {
        var network = Network;
        var masks = new Tensor<T>[encoded.Length];
        for (int f = 0; f < masks.Length; f++)
            masks[f] = network.DecodeMask(seg, encoded[f].Embedding, encoded[f].InputH, encoded[f].InputW, h, w);
        return masks.Length == 1 ? masks[0] : Engine.TensorConcatenate(masks, 0);
    }

    /// <summary>
    /// Phi-3's chat template (<c>phi3_instruct</c>, the MPT separator style) with the request and the answer
    /// "Sure, [SEG].": the ids before the visual tokens and the ids after them. Phi-3's <c>&lt;|system|&gt;</c>,
    /// <c>&lt;|end|&gt;</c>, <c>&lt;|user|&gt;</c> and <c>&lt;|assistant|&gt;</c> (32006, 32007, 32010, 32001 of 32,039) are
    /// counted from the end of the vocabulary.
    /// </summary>
    private (int[] Before, int[] After) PromptIds(string request)
    {
        int v = _options.LlmVocabSize, assistant = v - 38, system = v - 33, end = v - 32, user = v - 29, seg = v - 1;
        int[] Text(string text) => Tokenizer.Encode(text, withBos: false);
        var before = new List<int> { Tokenizer.BosId, system };
        before.AddRange(Text("\nYou are a helpful AI assistant."));
        before.Add(end);
        before.AddRange(Text("\n"));
        before.Add(user);
        before.AddRange(Text("\n"));
        var after = new List<int>(Text("\n" + request)) { end };
        after.AddRange(Text("\n"));
        after.Add(assistant);
        after.AddRange(Text("\nSure, "));
        after.Add(seg);
        after.AddRange(Text("."));
        after.Add(end);
        return (before.ToArray(), after.ToArray());
    }

    /// <summary>Only the modules VideoLISA's training updates (<see cref="LisaNetwork{T}.TrainableLayers"/>).</summary>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> candidates)
    {
        _trainable ??= new HashSet<Tensor<T>>(AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(Network.TrainableLayers().ToList()),
            TensorReferenceComparer<Tensor<T>>.Instance);
        return candidates.Where(_trainable.Contains).ToList();
    }

    /// <summary>The frozen modules are frozen parameters of the model.</summary>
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

    /// <summary>
    /// Creates VideoLISA's AdamW default when the caller supplies no optimizer. The base resolves this
    /// lazily after construction, so <c>_options</c> is already assigned by the time it runs.
    /// </summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer() => PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    WeightDecay = _options.WeightDecay,
                    UseAdaptiveLearningRate = false,
                }));
    #endregion

    #region Abstract Implementation
    /// <summary>
    /// Builds VideoLISA's network: CLIP, the projector, Phi-3, SAM and <c>text_hidden_fcs</c>.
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
            throw new NotSupportedException("VideoLISA builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new LisaNetwork<T>(Engine, layers, Configuration(_options));
        _network.Initialize(AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        Layers.AddRange(layers);
        _encoderLayerEnd = _network.ClipLayers.Count;
    }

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
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "VideoLISA" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };

    #endregion

    #region IReferringSegmentation Implementation
    /// <summary>
    /// Segments what <paramref name="expression"/> refers to in one image (a one-frame video).
    /// </summary>
    public override ReferringSegmentationResult<T> SegmentFromExpression(Tensor<T> image, string expression)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (expression is null) throw new ArgumentNullException(nameof(expression));
        if (!_useNativeMode) return base.SegmentFromExpression(image, expression);
        // One image of a batch (batch zero, as the Predict path selects it) is a one-frame video.
        return SegmentVideo(SingleImageBatch(image), expression)[0];
    }

    /// <inheritdoc/>
    protected override ReferringSegmentationResult<T> SegmentFromConversationInternal(
        Tensor<T> image, IReadOnlyList<(string Role, string Message)> conversationHistory, string currentQuery)
    {
        var context = string.Join(" ", conversationHistory.Select(c => c.Message));
        var fullQuery = string.IsNullOrEmpty(context) ? currentQuery : $"{context} {currentQuery}";
        return SegmentFromExpression(image, fullQuery);
    }

    /// <summary>
    /// One-Token-Seg-All on frames <c>[F, C, H, W]</c>: the LLM reads the sampled frames once and its one <c>[SEG]</c>
    /// embedding segments every frame.
    /// </summary>
    protected override List<ReferringSegmentationResult<T>> SegmentVideoFromExpressionInternal(Tensor<T> frames, string expression)
    {
        if (frames is null) throw new ArgumentNullException(nameof(frames));
        if (!_useNativeMode) return SegmentEachFrame(frames, expression);
        return SegmentVideo(frames.Rank == 4 ? frames : Engine.Reshape(frames, new[] { 1, frames.Shape[0], frames.Shape[1], frames.Shape[2] }), expression);
    }

    private List<ReferringSegmentationResult<T>> SegmentVideo(Tensor<T> frames, string expression)
    {
        var (before, after) = PromptIds($"{expression}. Please output the segmentation masks.");
        var logits = InferNative(() => SegmentFrames(EncodeFrames(frames), Network.SegEmbedding(before, VisualTokens(frames), after), frames.Shape[2], frames.Shape[3]));
        var results = new List<ReferringSegmentationResult<T>>(frames.Shape[0]);
        for (int f = 0; f < frames.Shape[0]; f++)
        {
            var frame = Engine.Reshape(Engine.TensorSlice(logits, new[] { f, 0, 0, 0 }, new[] { 1, 1, logits.Shape[2], logits.Shape[3] }),
                new[] { 1, logits.Shape[2], logits.Shape[3] });
            var result = BuildResult(Engine, NumOps, frame, _maskThreshold, expression);
            result.FrameIndex = f;
            results.Add(result);
        }
        return results;
    }
    #endregion
}
