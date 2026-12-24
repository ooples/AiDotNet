using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.Video;

/// <summary>
/// UniVS: Unified and Universal Video Segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Unified video segmentation across tasks. Video instance and panoptic segmentation.
///
/// Common use cases:
/// - Unified video segmentation across tasks
/// - Video instance and panoptic segmentation
/// - Referring video object segmentation
/// - Multi-task video understanding
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Prompts-as-queries unifying VIS, VPS, and VOS
/// - Target-specific prompt generation
/// - Per-object prompt memory: predicted masks are fed back as visual prompts
/// - Handles both automatic and prompted segmentation
/// </para>
/// <para>
/// <b>Reference:</b> Li et al., "UniVS: Unified and Universal Video Segmentation with Prompts as Queries", CVPR 2024.
/// </para>
/// <para>
/// <b>Implementation status:</b> the native layers are UniVS's segmentation network (MinghanLi/UniVS,
/// configs/univs/Base.yaml): a ResNet-50 (or Swin-L) backbone, Mask2Former's multi-scale deformable pixel decoder and
/// Mask2Former's masked-attention transformer decoder with 200 learnable queries and 9 layers; the per-frame output is
/// MaskFormer's semantic inference. Tracking uses UniVS's prompts-as-queries scheme on the pixel decoder's mask
/// features (sampled visual prompt tokens, prompt cross-attention, a prompt memory of the last five prompts). The
/// paper's CLIP text prompt encoder and the learned visual prompt encoder / ProCA layers are not available here: the
/// prompt query is formed parameter-free from the prompt tokens, as described on <see cref="PromptQuery"/>.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a UniVS model for unified multi-task video segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 480, inputWidth: 480, inputDepth: 3, outputSize: 80);
/// var model = new UniVS&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new UniVS&lt;double&gt;(architecture,
///     options: new UniVSOptions { NumClasses = 80, DropRate = 0.1, ModelSize = UniVSModelSize.R50 });
///
/// // Or load a pre-trained ONNX model for video instance/panoptic segmentation
/// var onnxModel = new UniVS&lt;double&gt;(architecture, "univs.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelTask(ModelTask.Tracking)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("UniVS: Unified and Universal Video Segmentation with Prompts as Queries", "https://arxiv.org/abs/2402.18115", Year = 2024, Authors = "Li et al.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 0.00005, WeightDecay = 0.05, MaxGradientNorm = 0.01,
                Schedule = AiDotNet.LearningRateSchedulers.LearningRateSchedulerType.MultiStep, DecayRate = 0.1,
                MilestoneFractions = [0.9661],
                Source = "UniVS (Li et al. 2024), configs/univs/Base.yaml SOLVER: AdamW with BASE_LR 0.00005 and weight decay 0.05, BACKBONE_MULTIPLIER 0.1 and full-model gradient clipping at 0.01; univs_r50_stage1.yaml decays the rate by detectron2's default GAMMA 0.1 at STEPS (342000,) of MAX_ITER 354000 (0.9661 of training).")]
public partial class UniVS<T> : Common.VideoSegmentationBase<T>, AiDotNet.Interfaces.ITrainingObjectiveProvider<T>
{
    private readonly UniVSOptions _options;

    #region Fields
    // Only UniVS's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from VideoSegmentationBase -> SegmentationModelBase.
    private readonly UniVSModelSize _modelSize;
    // UniVS's segmentation network: backbone, MSDeformAttn pixel decoder and Mask2Former's masked-attention decoder.
    private readonly Common.Mask2FormerNetworkConfiguration _configuration;
    private Common.Mask2FormerNetwork<T>? _network;

    // Draws the set-prediction loss's sampled points. The network shares this instance; as the model's own field it is part
    // of the model's state, so a clone or a restored checkpoint continues the stream.
    private Random? _trainingRandom;
    // True when no loss function was supplied: training then uses Mask2Former's set-prediction loss, as UniVS does.
    // The caller's loss function, null when none was given (then the set-prediction loss trains). A clone replays the
    // constructor with this, not with the base's resolved LossFunction, so it trains the same objective.
    private ILossFunction<T>? _lossFunction;
    private bool _usesSetPredictionLoss => _lossFunction is null;
    private bool _lazyShapesWarmed;
    #endregion

    #region Properties
    // SupportsTraining, NumClasses, MaxTrackedObjects and SupportsStreaming are all inherited:
    // SegmentationModelBase supplies the first two, and VideoSegmentationBase supplies the tracking
    // limit (256, passed to its constructor below) and the streaming flag, which already defaults
    // to true - exactly what the explicit interface implementations used to return.
    internal bool UseNativeMode => _useNativeMode;
    internal UniVSModelSize ModelSize => _modelSize;
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes UniVS in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function (default: CrossEntropyLoss).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable UniVS model.
    /// </para>
    /// </remarks>
    public UniVS(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        UniVSOptions? options = null)
        // The base stores the optimizer verbatim and defaults it lazily through CreateDefaultOptimizer.
        : base(architecture, optimizer, lossFunction, Validated(options ??= new UniVSOptions()).NumClasses, maxTrackedObjects: 256)
    {
        _options = options; Options = _options;
        _modelSize = _options.ModelSize;
        _lossFunction = lossFunction;
        _configuration = CreateConfiguration(_options, _height, _width, _channels);
        InitializeLayers();
        // Materialize every lazy conv/BN layer up front (one real eval-mode forward). DeepCopy /
        // Clone serialize the trained weights then rebuild a fresh instance and apply them via
        // SetParameters — which silently skips any layer still in its lazy, shape-unresolved state,
        // dropping those weights (Clone_AfterTraining, #1221 class). Resolving here guarantees the
        // freshly-constructed clone target already has concrete-shaped layers to receive them.
        ProbeLazyLayerShapes();
    }

    /// <summary>
    /// Initializes UniVS in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained UniVS from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public UniVS(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        UniVSOptions? options = null)
        : base(architecture, onnxModelPath, Validated(options ??= new UniVSOptions()).NumClasses, maxTrackedObjects: 256)
    {
        _options = options; Options = _options;
        _modelSize = _options.ModelSize;
        _configuration = CreateConfiguration(_options, _height, _width, _channels);
        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options (such as an IgnoreIndex this model
    // cannot honour) fail before the layers are built or the ONNX session opens.
    private static UniVSOptions Validated(UniVSOptions options)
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
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (!_useNativeMode) return PredictOnnx(input);
        // Ensure inference runs in eval mode so any per-layer inference-weight cache is
        // (re)synced to the latest trained weights. Without this a Predict issued right after a
        // Train step can serve stale cached packs — the trained model then predicts differently
        // from a freshly-deserialized clone that re-packs from current weights
        // (Clone_AfterTraining, #1221 class).
        SetTrainingMode(false);
        return Forward(input);
    }

    /// <summary>
    /// Builds the optimizer used when the constructor was given none: UniVS's detectron2 solver (configs/univs/Base.yaml:
    /// AdamW at 5e-5 with weight decay 0.05, BACKBONE_MULTIPLIER 0.1, full-model gradient clipping at 0.01; detectron2's
    /// WEIGHT_DECAY_NORM and WEIGHT_DECAY_EMBED of 0).
    /// </summary>
    /// <remarks>
    /// The set-prediction loss uses Hungarian matching, so a small parameter change can flip an assignment and produce
    /// an abrupt gradient; clipping bounds what one such flip can do.
    /// </remarks>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        if (_network is null) return base.CreateDefaultOptimizer();
        var solver = new Common.DetectronSolver(5e-5, 0.05, BackboneMultiplier: 0.1, ClipValue: 0.01, NoNormDecay: true, NoEmbeddingDecay: true);
        var spec = _network.Spec;
        var embeddings = new[] { spec.QueryFeaturesIndex, spec.QueryEmbedIndex, spec.LevelIndex }
            .Where(index => index >= 0).Select(index => _network.DecoderLayers[index]);
        return PaperOptimizerFactory.VerifyHandBuilt(this, solver.Create(CollectTrainableParameters(),
            Layers.Take(_network.PixelDecoderLayerStart), embeddings,
            LayersIncludingComponents().Cast<object?>().Concat(_network.PixelDecoder.EncoderLayers)));
    }

    #endregion

    #region Private Methods
    /// <summary>
    /// UniVS's segmentation network for <paramref name="options"/> (configs/univs/Base.yaml): the R50 or Swin-L backbone,
    /// Mask2Former's MSDeformAttnPixelDecoder (6 layers over res3-res5, 1024-wide FFNs) and Mask2Former's masked-attention
    /// decoder with 200 queries and 9 layers.
    /// </summary>
    internal static Common.Mask2FormerNetworkConfiguration CreateConfiguration(UniVSOptions options, int height, int width, int channels = 3)
    {
        if (options.NumQueries < 1) throw new ArgumentException("NumQueries must be positive.", nameof(options));
        var backbone = options.ModelSize == UniVSModelSize.SwinLarge
            ? Common.MultiScaleBackboneConfiguration.Swin(192, new[] { 2, 2, 18, 2 }, new[] { 6, 12, 24, 48 }, 12, height, width, 0.3, channels)
            : Common.MultiScaleBackboneConfiguration.ResNet(new[] { 3, 4, 6, 3 }, channels);
        var configuration = options.ArchitectureOverride
            ?? new Common.Mask2FormerNetworkConfiguration { Backbone = backbone, Queries = options.NumQueries };
        return configuration with { Classes = options.NumClasses };
    }

    /// <inheritdoc />
    /// <remarks>
    /// Backbone, pixel decoder and masked-attention decoder, then Mask2Former's semantic inference on the last decoder
    /// layer's prediction <c>[B, K, H, W]</c> at the input size. Layers supplied through <c>Architecture.Layers</c> run
    /// as a sequential chain instead.
    /// </remarks>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        Tensor<T> output;
        if (_network is null)
        {
            output = input;
            foreach (var layer in Layers) output = layer.Forward(output);
        }
        else
        {
            var predictions = _network.Forward(input);
            output = Common.Mask2FormerNetwork<T>.SemanticInference(Engine, predictions[predictions.Count - 1], input.Shape[2], input.Shape[3]);
        }

        if (!hasBatch) output = RemoveBatchDimension(output);
        return output;
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        EnsureLayerRandomSeedsWired();
        return Forward(input);
    }

    /// <inheritdoc />
    /// <remarks>A loss configured after construction replaces the set-prediction objective, as the constructor's does.</remarks>
    private protected override void OnLossFunctionConfigured(ILossFunction<T> lossFunction) => _lossFunction = lossFunction;

    /// <summary>Trains with Mask2Former's set-prediction loss (UniVS's segmentation loss) when no loss function was given.</summary>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
    {
        if (!_usesSetPredictionLoss || _network is null) return false;
        if (!_useNativeMode) throw new NotSupportedException("Training is not supported in ONNX inference mode.");
        TrainWithCustomObjective(input, expected, SetPredictionLoss, Optimizer);
        return true;
    }

    /// <inheritdoc/>
    TrainingObjectiveKind AiDotNet.Interfaces.ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    /// <inheritdoc/>
    Tensor<T> AiDotNet.Interfaces.ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <summary>
    /// The objective a training step minimizes: the set-prediction loss (Hungarian-matched class cross-entropy, mask
    /// BCE and Dice over every decoder layer), or the configured loss when one was given. It goes through the family's
    /// evaluation, so it is not a step and reads a fixed point sample: evaluating it no longer advanced the generator the
    /// next step draws from, nor compared a different sample before and after a step.
    /// </summary>
    T AiDotNet.Interfaces.ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
        => Common.Mask2FormerNetwork<T>.EvaluateTrainingObjective(this,
            _usesSetPredictionLoss && _network is not null && _useNativeMode ? SetPredictionLoss : null, input, target,
            _network?.TrainingRandom);

    /// <summary>The set-prediction loss of one training batch, recomputed from the input.</summary>
    internal Tensor<T> SetPredictionLoss(Tensor<T> input, Tensor<T> expected)
    {
        var network = _network ?? throw new InvalidOperationException("The native network is not initialized.");
        bool hasBatch = input.Rank == 4;
        var batched = hasBatch ? input : AddBatchDimension(input);
        var target = hasBatch ? expected : Engine.Reshape(expected, new[] { 1 }.Concat(expected.Shape.ToArray()).ToArray());
        return Common.Mask2FormerNetwork<T>.SetPredictionLoss(Engine, network.Forward(batched), target, _numClasses, _options.IgnoreIndex,
            network.TrainingRandom);
    }

    /// <summary>
    /// Resolves the lazy layers through one real forward: the network is not a sequential layer chain. A ResNet backbone
    /// sizes every weight by channel count, so it is probed at 64x64; a Swin backbone's token grid is fixed at construction.
    /// </summary>
    protected override void ResolveLazyLayerShapes()
    {
        if (_lazyShapesWarmed) return;
        if (_network is null) { if (_useNativeMode) base.ResolveLazyLayerShapes(); _lazyShapesWarmed = true; return; }
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        // Supplied layers were measured at the model's size, which decides the map each stride reads.
        bool resnet = _configuration.Backbone.Kind == Common.MultiScaleBackboneKind.ResNet
            && Architecture.Layers is not { Count: > 0 };
        int probeHeight = resnet ? Math.Min(_height, 64) : _height, probeWidth = resnet ? Math.Min(_width, 64) : _width;
        using (InferenceMode.Enter())
        {
            _network.Forward(new Tensor<T>(new[] { 1, _channels, probeHeight, probeWidth }));
        }

        _lazyShapesWarmed = true;
    }

    /// <summary>Registers the pixel decoder's deformable encoder layers, which are parameter modules rather than layers.</summary>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent("univs-pixel-decoder-encoder", new DelegatingCvParameterModule<T>(EncoderParameterSources));
    }

    private IEnumerable<AiDotNet.Interfaces.IParameterSource<T>?> EncoderParameterSources()
        => _network is null ? Enumerable.Empty<AiDotNet.Interfaces.IParameterSource<T>?>() : _network.PixelDecoder.EncoderLayers;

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
        if (_configuration is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        Common.IMultiScaleBackbone<T>? supplied = null;
        if (Architecture.Layers is { Count: > 0 })
        {
            if (Layers.Count == 0) Layers.AddRange(Architecture.Layers);
            if (!SuppliesBackbone(_options.CustomLayerRole))
            {
                _encoderLayerEnd = Architecture.Layers.Count;
                return;
            }

            supplied = SuppliedBackbone();
        }

        var layers = new List<LayerBase<T>>();
        _network = new Common.Mask2FormerNetwork<T>(Engine, layers, _configuration,
            _trainingRandom = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42), supplied);
        Layers.AddRange(layers);
        _encoderLayerEnd = Layers.Count;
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
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "UniVS" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "ModelSize", _modelSize.ToString() }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };


    #endregion

    #region IVideoSegmentation Implementation
    // UniVS (Li et al. 2024) treats prompts as queries. Every tracked object owns a prompt memory pool: the
    // visual sampler draws NumPromptPoints points from each visual prompt (the initial mask, then every
    // predicted mask fed back) and stores their pixel embeddings as prompt tokens. A frame's query for the
    // object is the mean of its pool's tokens, refined by prompt cross-attention (ProCA) over the same
    // tokens, and the mask is the query's dot product with the pixel embedding. The frame counter,
    // tracked-id list and initialized flag live on VideoSegmentationBase.
    [Scratch]
    private readonly Dictionary<int, List<Tensor<T>>> _promptMemory = [];
    private int[] _objectIds = Array.Empty<int>();
    private int _maskHeight;
    private int _maskWidth;
    [Scratch]
    private readonly Dictionary<int, Tensor<T>> _corrections = [];

    /// <summary>The backbone's coarsest features are 32 times smaller than the frame.</summary>
    private const int Stride = 32;

    /// <summary>
    /// The pixel embedding <c>[D, h*w]</c> of <paramref name="frame"/>: the pixel decoder's stride-4 mask features.
    /// <c>Frame</c> is the frame's own size when it was padded to multiples of 32, null when a network without this
    /// structure (ONNX or custom layers) got it as it is.
    /// </summary>
    /// <remarks>Without padding, a frame of another size is resized by a factor other than 4 on the way back, which shifts
    /// the mask. The paper doesn't say how such frames are tracked; the padding on both sides follows XMem.</remarks>
    private (Tensor<T> Embedding, int Height, int Width, (int Height, int Width)? Frame) EmbedFrame(Tensor<T> frame)
    {
        if (frame is null) throw new ArgumentNullException(nameof(frame));
        var batched = frame.Rank == 4 ? frame : AddBatchDimension(frame);
        using var noGrad = new NoGradScope<T>();
        if (!_useNativeMode)
        {
            var output = Predict(batched);
            int od = output.Shape[1], oh = output.Shape[2], ow = output.Shape[3];
            return (Engine.Reshape(output, new[] { od, oh * ow }), oh, ow, null);
        }

        SetTrainingMode(false);
        if (_network is null)
        {
            var chained = Predict(batched);
            int cd = chained.Shape[1], ch = chained.Shape[2], cw = chained.Shape[3];
            return (Engine.Reshape(chained, new[] { cd, ch * cw }), ch, cw, null);
        }

        var (features, _) = _network.Encode(Common.StridePadding.Pad(batched, Stride, Common.PadPlacement.Centered));                    // [1, D, h, w]
        int d = features.Shape[1], h = features.Shape[2], w = features.Shape[3];
        return (Engine.Reshape(features, new[] { d, h * w }), h, w, (batched.Shape[2], batched.Shape[3]));
    }

    /// <summary>The masks <c>[O, H, W]</c> on the grid of the pixel embedding, padded as the frame was.</summary>
    private Tensor<T> ToGrid(Tensor<T> masks, int h, int w, (int Height, int Width)? frame)
    {
        if (frame is { } size)
        {
            int o = masks.Shape[0];
            var onFrame = Common.VideoTrackingOps.Resize(masks, size.Height, size.Width, InterpolateMode.Bilinear);
            var padded = Common.StridePadding.Pad(
                Engine.Reshape(onFrame, new[] { 1, o, size.Height, size.Width }), Stride, Common.PadPlacement.Centered);
            masks = Engine.Reshape(padded, new[] { o, padded.Shape[2], padded.Shape[3] });
        }

        return Common.VideoTrackingOps.Resize(masks, h, w, InterpolateMode.Area);
    }

    /// <summary>Mask logits <c>[1, h, w]</c> on the grid of the pixel embedding, at the masks' size without the padding.</summary>
    private Tensor<T> FromGrid(Tensor<T> logits, (int Height, int Width)? frame)
    {
        if (frame is { } size)
        {
            int height = Common.StridePadding.Padded(size.Height, Stride), width = Common.StridePadding.Padded(size.Width, Stride);
            var padded = Common.VideoTrackingOps.Resize(logits, height, width, InterpolateMode.Bilinear);
            var cropped = Common.StridePadding.Crop(
                Engine.Reshape(padded, new[] { 1, 1, height, width }), size.Height, size.Width, Stride, Common.PadPlacement.Centered);
            logits = Engine.Reshape(cropped, new[] { 1, size.Height, size.Width });
        }

        return Common.VideoTrackingOps.Resize(logits, _maskHeight, _maskWidth, InterpolateMode.Bilinear);
    }

    /// <summary>
    /// The visual sampler: up to <paramref name="count"/> points spread evenly, in raster order, over the pixels
    /// of <paramref name="mask"/> (<c>[h*w]</c>) at or above 0.5. Null when the mask is empty.
    /// </summary>
    internal static Tensor<int>? SamplePromptPoints(Tensor<T> mask, int count)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int[] foreground = engine.TensorGreaterEqual(
            mask, Tensor<T>.CreateDefault(mask.Shape.ToArray(), ops.FromDouble(0.5))).Cast<int>().ToArray();
        var positions = new List<int>();
        for (int i = 0; i < foreground.Length; i++)
        {
            if (foreground[i] != 0) positions.Add(i);
        }

        if (positions.Count == 0) return null;
        int l = Math.Min(count, positions.Count);
        var picked = new int[l];
        for (int j = 0; j < l; j++) picked[j] = positions[(int)((long)j * positions.Count / l)];
        return new Tensor<int>(picked, new[] { l });
    }

    /// <summary>
    /// The object query from its prompt tokens <c>[L, D]</c>: the token mean <c>q0</c> (P-&gt;Q), then prompt
    /// cross-attention <c>q = q0 + softmax(q0 P^T / sqrt(D)) P</c>.
    /// </summary>
    internal static Tensor<T> PromptQuery(Tensor<T> tokens)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int d = tokens.Shape[1];
        var initial = engine.ReduceMean(tokens, new[] { 0 }, true);                                         // [1, D]
        // The 1 / sqrt(D) scale is applied to q0 before the product, so the dot products are formed already scaled:
        // unscaled, a 64-wide product of entries near 32 is 65536 and overflows Half before the scale could apply.
        var attention = engine.TensorSoftmax(engine.TensorMatMul(
            engine.TensorMultiplyScalar(initial, ops.FromDouble(1.0 / Math.Sqrt(d))), engine.TensorTranspose(tokens)), 1);
        return engine.TensorAdd(initial, engine.TensorMatMul(attention, tokens));
    }

    /// <summary>Adds the prompt tokens of <paramref name="mask"/> (<c>[h*w]</c>) to an object's pool.</summary>
    private void Remember(int objectId, Tensor<T> embedding, Tensor<T> mask)
    {
        var points = SamplePromptPoints(mask, _options.NumPromptPoints);
        if (points is null) return;
        var tokens = Engine.TensorTranspose(Engine.TensorIndexSelect(embedding, points, 1));               // [l, D]
        if (!_promptMemory.TryGetValue(objectId, out var pool))
        {
            pool = new List<Tensor<T>>();
            _promptMemory[objectId] = pool;
        }

        AppendToMemory(pool, tokens, _options.PromptMemoryLength);
    }

    /// <summary>
    /// Appends a visual prompt to an object's memory pool and keeps only the <paramref name="length"/> most recent
    /// prompts, as the official UniVS code does (<c>prompt_memory[:, -num_prev_frames_memory:]</c> with
    /// <c>NUM_PREV_FRAMES_MEMORY = 5</c>); no earlier prompt is pinned.
    /// </summary>
    internal static void AppendToMemory(List<Tensor<T>> pool, Tensor<T> tokens, int length)
    {
        if (pool is null) throw new ArgumentNullException(nameof(pool));
        if (tokens is null) throw new ArgumentNullException(nameof(tokens));
        if (length < 1) throw new ArgumentOutOfRangeException(nameof(length), "The prompt memory keeps at least one prompt.");
        pool.Add(tokens);
        if (pool.Count > length) pool.RemoveRange(0, pool.Count - length);
    }

    /// <summary>Feeds the masks <c>[O, H, W]</c> back to the prompt memory as visual prompts.</summary>
    private void RememberMasks(Tensor<T> embedding, Tensor<T> masks, int h, int w, (int Height, int Width)? size)
    {
        var small = ToGrid(masks, h, w, size);
        for (int i = 0; i < _objectIds.Length; i++)
        {
            var mask = Engine.Reshape(Engine.TensorSlice(small, new[] { i, 0, 0 }, new[] { 1, h, w }), new[] { h * w });
            Remember(_objectIds[i], embedding, mask);
        }
    }

    /// <inheritdoc/>
    protected override void InitializeTrackingInternal(Tensor<T> frame, Tensor<T> masks, int[] objectIds)
    {
        var objectMasks = Common.VideoTrackingOps.AsObjectMasks(masks, nameof(masks));
        if (objectMasks.Shape[0] != objectIds.Length)
            throw new ArgumentException($"Give one mask per object ({objectIds.Length}).", nameof(masks));
        if (_options.NumPromptPoints < 1) throw new InvalidOperationException("NumPromptPoints must be positive.");
        if (_options.PromptMemoryLength < 1) throw new InvalidOperationException("PromptMemoryLength must be positive.");
        _maskHeight = objectMasks.Shape[1];
        _maskWidth = objectMasks.Shape[2];
        _objectIds = objectIds.ToArray();
        _promptMemory.Clear();
        _corrections.Clear();
        var (embedding, h, w, size) = EmbedFrame(frame);
        using var noGrad = new NoGradScope<T>();
        RememberMasks(embedding, objectMasks, h, w, size);
    }

    /// <inheritdoc/>
    protected override VideoSegmentationResult<T> PropagateToFrameInternal(Tensor<T> frame, int frameIndex)
    {
        var (embedding, h, w, size) = EmbedFrame(frame);
        int o = _objectIds.Length, hm = _maskHeight, wm = _maskWidth;
        using var noGrad = new NoGradScope<T>();
        var rows = new Tensor<T>[o];
        for (int i = 0; i < o; i++)
        {
            int id = _objectIds[i];
            if (_corrections.TryGetValue(id, out var correction))
            {
                // A corrected object is prompted with its correction mask on this frame.
                if (correction.Rank != 2 || correction.Shape[0] != hm || correction.Shape[1] != wm)
                {
                    // The rejected correction is dropped first: left queued, it threw again on every later frame.
                    _corrections.Remove(id);
                    throw new ArgumentException($"A correction mask must be [{hm}, {wm}].");
                }
                rows[i] = Engine.Reshape(correction, new[] { 1, hm, wm });
                continue;
            }

            if (!_promptMemory.TryGetValue(id, out var pool) || pool.Count == 0)
            {
                rows[i] = new Tensor<T>(new[] { 1, hm, wm });
                continue;
            }

            var query = PromptQuery(Engine.TensorConcatenate(pool.ToArray(), 0));                          // [1, D]
            var logits = Engine.Reshape(Engine.TensorMatMul(query, embedding), new[] { 1, h, w });
            rows[i] = Engine.TensorSigmoid(FromGrid(logits, size));
        }

        _corrections.Clear();
        var masks = o == 0 ? new Tensor<T>(new[] { 0, hm, wm }) : Engine.TensorConcatenate(rows, 0);
        RememberMasks(embedding, masks, h, w, size);
        var (confidences, visible) = Common.VideoTrackingOps.Statistics(masks);
        return new VideoSegmentationResult<T>
        {
            Masks = masks,
            ObjectIds = _objectIds.ToArray(),
            Confidences = confidences,
            FrameIndex = frameIndex,
            IsVisible = visible
        };
    }

    /// <inheritdoc/>
    public override void AddCorrection(int objectId, Tensor<T> correctionMask)
    {
        if (correctionMask is null) throw new ArgumentNullException(nameof(correctionMask));
        _corrections[objectId] = correctionMask;
    }

    /// <inheritdoc/>
    protected override void ResetTrackingInternal()
    {
        _promptMemory.Clear();
        _objectIds = Array.Empty<int>();
        _corrections.Clear();
    }
    #endregion
}
