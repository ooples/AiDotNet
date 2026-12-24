using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.Video;

/// <summary>
/// DEVA: Tracking Anything with Decoupled Video Segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Video object segmentation and tracking. Open-world video segmentation.
///
/// Common use cases:
/// - Video object segmentation and tracking
/// - Open-world video segmentation
/// - Video editing and compositing
/// - Surveillance and activity monitoring
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Decoupled image segmentation + temporal propagation
/// - Bi-directional temporal propagation module
/// - Works with any image segmentation model as front-end
/// - Online processing for real-time video segmentation
/// </para>
/// <para>
/// <b>Reference:</b> Cheng et al., "Tracking Anything with Decoupled Video Segmentation", ICCV 2023.
/// </para>
/// <para>
/// <b>Implementation:</b> the image-level model is Mask2Former on the shared network (R50 for
/// <see cref="DEVAModelSize.Base"/>, R101 for <see cref="DEVAModelSize.Large"/>; a Swin backbone when
/// <see cref="DEVAOptions.ChannelDimensions"/> is set). The temporal propagation model follows
/// hkchengrex/Tracking-Anything-with-DEVA (built on XMem): a ResNet-50 key encoder to <c>layer3</c> with the key
/// projection (key 64, shrinkage, selection), a ResNet-18 value encoder on image, mask and other objects fused with the
/// 1/16 key features by a CBAM fusion block (value 512), the 64-channel sensory memory, the mask decoder, and memory
/// reading with the anisotropic L2 affinity (top-k 30 at inference). <see cref="DEVAOptions.UseGroupNormalization"/>
/// replaces the one BatchNorm outside the ResNets (CBAM's spatial attention) with GroupNorm.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a DEVA model for decoupled video object segmentation and tracking
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.BinaryClassification,
///     inputHeight: 480, inputWidth: 480, inputDepth: 3, outputSize: 1);
/// var model = new DEVA&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new DEVA&lt;double&gt;(architecture,
///     options: new DEVAOptions { NumClasses = 1, DropRate = 0, ModelSize = DEVAModelSize.Base });
///
/// // Or load a pre-trained ONNX model for video tracking inference
/// var onnxModel = new DEVA&lt;double&gt;(architecture, "deva.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelTask(ModelTask.Tracking)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Tracking Anything with Decoupled Video Segmentation", "https://arxiv.org/abs/2309.03903", Year = 2023, Authors = "Cheng et al.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-5,
                Phase = TrainingPhase.PreTraining,
                Source = "Cheng et al. 2023, Sec. 4: the AdamW optimizer, with a learning rate of 2e-5 "
                        + "for 80,000 iterations during pre-training. The Adam appearing elsewhere in "
                        + "the paper is the author Hartwig Adam in a reference. Routing is handled by "
                        + "SegmentationModelBase.CreateDefaultOptimizer, which consults "
                        + "PaperOptimizerFactory itself, so no call is inserted here.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-5,
                Phase = TrainingPhase.FineTuning,
                Source = "Cheng et al. 2023, Sec. 4: main training uses a learning rate of 1e-5 for "
                        + "150,000 iterations.")]
public partial class DEVA<T> : Common.VideoSegmentationBase<T>, ITrainingObjectiveProvider<T>, ITrainingInputContract
{
    private readonly DEVAOptions _options;

    // Only DEVA's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from VideoSegmentationBase -> SegmentationModelBase.
    // The caller's loss argument, kept verbatim (including null) so the clone plan replays null rather than
    // NeuralNetworkBase.LossFunction's resolved default: a clone then still trains the set-prediction loss.
    private ILossFunction<T>? _lossFunction;
    private Common.Mask2FormerNetwork<T>? _image;

    // Draws the set-prediction loss's sampled points. The network shares this instance; as the model's own field it is part
    // of the model's state, so a clone or a restored checkpoint continues the stream.
    private Random? _trainingRandom;
    private DEVAPropagationNetwork<T>? _propagation;
    private bool _lazyShapesResolved;

    internal bool UseNativeMode => _useNativeMode;
    internal DEVAModelSize ModelSize => _options.ModelSize;

    /// <summary>The image-level network, or null for custom layers or ONNX.</summary>
    internal Common.Mask2FormerNetwork<T>? ImageNetwork => _image;

    /// <summary>The temporal propagation network, or null for custom layers or ONNX.</summary>
    internal DEVAPropagationNetwork<T>? PropagationNetwork => _propagation;

    /// <summary>
    /// Initializes DEVA in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function. When omitted the image-level model trains with the Mask2Former
    /// set-prediction loss.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable DEVA model: an image segmentation model and a temporal propagation
    /// model that carries its segments through a video.
    /// </para>
    /// </remarks>
    public DEVA(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        DEVAOptions? options = null)
        : base(architecture, optimizer, lossFunction ?? ((options ??= new DEVAOptions()).NumClasses == 1
            ? (ILossFunction<T>)new BinaryCrossEntropyWithLogitsLoss<T>()
            : new CrossEntropyWithLogitsLoss<T>()), (options ??= new DEVAOptions()).NumClasses, maxTrackedObjects: 128)
    {
        _options = options; Options = _options;
        _options.Validate();
        _lossFunction = lossFunction;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes DEVA in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public DEVA(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        DEVAOptions? options = null)
        : base(architecture, onnxModelPath, (options ??= new DEVAOptions()).NumClasses, maxTrackedObjects: 128)
    {
        _options = options; Options = _options;
        _options.Validate();
        InitializeLayers();
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? Forward(input) : PredictOnnx(input);

    /// <summary>The native optimizer.</summary>
    /// <exception cref="InvalidOperationException">Thrown when called on an ONNX-mode model.</exception>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
        => Optimizer ?? throw new InvalidOperationException("A native DEVA optimizer is not available in ONNX mode.");

    /// <summary>
    /// The paper configuration: Mask2Former (R50 for <see cref="DEVAModelSize.Base"/>, R101 for
    /// <see cref="DEVAModelSize.Large"/>, 100 queries) as the image-level model, and DEVA's propagation model.
    /// </summary>
    internal static DEVAConfiguration PaperConfiguration(DEVAModelSize size, int classes, int channels = 3) => new()
    {
        Image = new Common.Mask2FormerNetworkConfiguration
        {
            Backbone = Common.MultiScaleBackboneConfiguration.ResNet(size == DEVAModelSize.Large ? new[] { 3, 4, 23, 3 } : new[] { 3, 4, 6, 3 }, channels),
            Classes = classes,
        },
        Propagation = new DEVAPropagationConfiguration { ImageChannels = channels },
    };

    /// <summary>
    /// The configuration the options select: the paper configuration, with a Swin image backbone of
    /// <see cref="DEVAOptions.ChannelDimensions"/> and <see cref="DEVAOptions.StageDepths"/> when given (heads of 32
    /// channels, window 7) and the image model's width from <see cref="DEVAOptions.DecoderDimension"/>.
    /// </summary>
    private DEVAConfiguration Configuration()
    {
        // An override (reduced widths for tests) replaces the paper configuration; the options still apply on top.
        var configuration = _options.ArchitectureOverride ?? PaperConfiguration(_options.ModelSize, _numClasses, _channels);
        var image = configuration.Image with { Classes = _numClasses };
        if (_options.ChannelDimensions is not null || _options.StageDepths is not null)
        {
            var channels = _options.ChannelDimensions?.ToArray() ?? new[] { 96, 192, 384, 768 };
            var depths = _options.StageDepths?.ToArray() ?? new[] { 2, 2, 6, 2 };
            if (channels.Length != 4 || channels.Any(v => v <= 0) || depths.Length != 4 || depths.Any(v => v <= 0))
                throw new ArgumentException("DEVA ChannelDimensions and StageDepths must contain four positive values.");
            for (int s = 1; s < 4; s++)
                if (channels[s] != 2 * channels[s - 1])
                    throw new ArgumentException("Each DEVA channel dimension must be twice the preceding stage (a Swin backbone).");
            image = image with
            {
                Backbone = Common.MultiScaleBackboneConfiguration.Swin(channels[0], depths,
                    channels.Select(c => Math.Max(1, c / 32)).ToArray(), 7, _height, _width, _options.DropRate, _channels),
            };
        }
        if (_options.DecoderDimension is int dim)
        {
            if (dim <= 0 || dim % 8 != 0)
                throw new ArgumentException("DEVA DecoderDimension must be a positive multiple of the 8 attention heads.");
            image = image with { Dim = dim };
        }
        return configuration with
        {
            Image = image,
            Propagation = configuration.Propagation with { GroupNormalization = _options.UseGroupNormalization, ImageChannels = _channels },
        };
    }

    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4; if (!hasBatch) input = AddBatchDimension(input);
        Tensor<T> output;
        if (_image is null)
        {
            output = input;
            foreach (var layer in Layers) output = layer.Forward(output);
        }
        else
        {
            var predictions = _image.Forward(input);
            output = Common.Mask2FormerNetwork<T>.SemanticInference(Engine, predictions[predictions.Count - 1], input.Shape[2], input.Shape[3]);
        }
        if (!hasBatch) output = RemoveBatchDimension(output);
        return output;
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    /// <remarks>A loss configured after construction replaces the set-prediction objective, as the constructor's does.</remarks>
    private protected override void OnLossFunctionConfigured(ILossFunction<T> lossFunction) => _lossFunction = lossFunction;

    /// <summary>Trains the stage <see cref="DEVAOptions.TrainingStage"/> selects: the temporal propagation model on a
    /// frame pair, or the image-level model with the Mask2Former set-prediction loss when no loss function was given.</summary>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
    {
        if (TrainsPropagation)
        {
            TrainWithCustomObjective(input, expected, PropagationObjective, Optimizer);
            return true;
        }
        if (!TrainsSetPredictionLoss) return false;
        if (!_useNativeMode) throw new NotSupportedException("Training is not supported in ONNX inference mode.");
        TrainWithCustomObjective(input, expected, SetPredictionLoss, Optimizer);
        return true;
    }

    /// <summary>Whether Train runs the set-prediction loss (no loss function was given and the native network exists)
    /// rather than the standard step on the configured loss.</summary>
    private bool TrainsSetPredictionLoss => _lossFunction is null && _image is not null;

    /// <summary>Whether Train updates the temporal propagation model (<see cref="DEVATrainingStage.TemporalPropagation"/>).</summary>
    private bool TrainsPropagation => _options.TrainingStage == DEVATrainingStage.TemporalPropagation && _useNativeMode;

    /// <summary>One frame pair: two frames <c>[2, C, H, W]</c> and their object masks <c>[2, O, H, W]</c>.</summary>
    private void ValidateFramePair(Tensor<T> frames, Tensor<T> masks)
    {
        if (frames.Rank != 4 || frames.Shape[0] != 2 || frames.Shape[1] != _channels)
            throw new ArgumentException($"Propagation training takes a frame pair [2, {_channels}, H, W]; got [{string.Join(", ", frames.Shape.ToArray())}].", nameof(frames));
        if (masks.Rank != 4 || masks.Shape[0] != 2 || masks.Shape[1] < 1 || masks.Shape[2] != frames.Shape[2] || masks.Shape[3] != frames.Shape[3])
            throw new ArgumentException($"Propagation training takes the objects' masks [2, O, {frames.Shape[2]}, {frames.Shape[3]}] with O >= 1; got [{string.Join(", ", masks.Shape.ToArray())}].", nameof(masks));
    }

    /// <summary>The model trains a supervised objective: the set-prediction loss against the semantic target.</summary>
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    /// <summary>The temporal propagation stage trains on frame pairs <c>[N, 2, C, H, W]</c>, which Predict (single
    /// frames) does not take; the optimizer then scores it by the propagation objective.</summary>
    bool ITrainingInputContract.TrainsOnPredictInputs => !TrainsPropagation;

    /// <inheritdoc/>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <summary>The objective Train descends: the set-prediction loss, or the standard objective of the loss function
    /// given to the constructor.</summary>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
        => Common.Mask2FormerNetwork<T>.EvaluateTrainingObjective(this, TrainsPropagation ? PropagationObjective : TrainsSetPredictionLoss ? SetPredictionLoss : null, input, target);

    /// <summary>The propagation model's loss: of one frame pair <c>[2, C, H, W]</c> / <c>[2, O, H, W]</c>, or the mean
    /// over a batch of pairs <c>[N, 2, C, H, W]</c> / <c>[N, 2, O, H, W]</c>.</summary>
    private Tensor<T> PropagationObjective(Tensor<T> frames, Tensor<T> masks)
    {
        var propagation = _propagation ?? throw new InvalidOperationException("The native network is not initialized.");
        if (frames.Rank == 4)
        {
            ValidateFramePair(frames, masks);
            return propagation.PropagationLoss(frames, masks);
        }
        if (frames.Rank != 5 || masks.Rank != 5 || frames.Shape[0] != masks.Shape[0] || frames.Shape[0] < 1)
            throw new ArgumentException($"Propagation training takes frame pairs [N, 2, C, H, W] with masks [N, 2, O, H, W]; got [{string.Join(", ", frames.Shape.ToArray())}] and [{string.Join(", ", masks.Shape.ToArray())}].", nameof(frames));
        int n = frames.Shape[0];
        var pairShape = frames.Shape.ToArray().Skip(1).ToArray();
        var maskShape = masks.Shape.ToArray().Skip(1).ToArray();
        Tensor<T>? total = null;
        for (int i = 0; i < n; i++)
        {
            var pair = Engine.Reshape(Engine.TensorSlice(frames, new[] { i, 0, 0, 0, 0 }, new[] { 1 }.Concat(pairShape).ToArray()), pairShape);
            var pairMasks = Engine.Reshape(Engine.TensorSlice(masks, new[] { i, 0, 0, 0, 0 }, new[] { 1 }.Concat(maskShape).ToArray()), maskShape);
            ValidateFramePair(pair, pairMasks);
            var loss = propagation.PropagationLoss(pair, pairMasks);
            total = total is null ? loss : Engine.TensorAdd(total, loss);
        }
        if (total is null) throw new InvalidOperationException("No frame pair.");
        return n == 1 ? total : Engine.TensorMultiplyScalar(total, NumOps.FromDouble(1.0 / n));
    }

    /// <summary>The image-level model's set-prediction loss of one training batch.</summary>
    internal Tensor<T> SetPredictionLoss(Tensor<T> input, Tensor<T> expected)
    {
        var network = _image ?? throw new InvalidOperationException("The native network is not initialized.");
        bool hasBatch = input.Rank == 4;
        var batched = hasBatch ? input : AddBatchDimension(input);
        var target = hasBatch ? expected : Engine.Reshape(expected, new[] { 1 }.Concat(expected.Shape.ToArray()).ToArray());
        return Common.Mask2FormerNetwork<T>.SetPredictionLoss(Engine, network.Forward(batched), target, _numClasses, _options.IgnoreIndex,
            network.TrainingRandom);
    }

    /// <summary>
    /// One training step of the temporal propagation model on a frame pair: <paramref name="frames"/> <c>[2, C, H, W]</c>
    /// and their object masks <paramref name="masks"/> <c>[2, O, H, W]</c>; frame 0's masks are propagated to frame 1.
    /// </summary>
    internal void TrainPropagation(Tensor<T> frames, Tensor<T> masks)
    {
        var propagation = _propagation ?? throw new InvalidOperationException("The native network is not initialized.");
        ValidateFramePair(frames, masks);
        SetTrainingMode(true);
        TrainWithCustomObjective(frames, masks, propagation.PropagationLoss, Optimizer);
        SetTrainingMode(false);
    }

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

    /// <summary>Builds the image-level model and the temporal propagation model.</summary>
    protected override void InitializeLayers()
    {
        if (_options is null || _image is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        Common.IMultiScaleBackbone<T>? supplied = null;
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            if (Layers.Count > 0) return;
            Layers.AddRange(Architecture.Layers);
            if (!SuppliesBackbone(_options.CustomLayerRole))
            {
                _encoderLayerEnd = Architecture.Layers.Count / 2;
                return;
            }

            supplied = SuppliedBackbone();
        }

        var configuration = Configuration();
        var layers = new List<LayerBase<T>>();
        var trainingRandom = _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42);
        _image = new Common.Mask2FormerNetwork<T>(Engine, layers, configuration.Image, trainingRandom, supplied);
        _encoderLayerEnd = Layers.Count + layers.Count;
        _propagation = new DEVAPropagationNetwork<T>(Engine, layers, configuration.Propagation, trainingRandom);
        Layers.AddRange(layers);
    }

    /// <summary>Registers the image model's deformable encoder layers, which are parameter modules rather than layers.</summary>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent("deva-image-pixel-decoder-encoder", new DelegatingCvParameterModule<T>(EncoderParameterSources));
    }

    private IEnumerable<AiDotNet.Interfaces.IParameterSource<T>?> EncoderParameterSources()
        => _image is null ? Enumerable.Empty<AiDotNet.Interfaces.IParameterSource<T>?>() : _image.PixelDecoder.EncoderLayers;

    /// <summary>Resolves the lazy layers through real forwards of both networks: neither is a sequential layer chain.</summary>
    protected override void ResolveLazyLayerShapes()
    {
        if (_lazyShapesResolved) return;
        if (_image is null || _propagation is null) { base.ResolveLazyLayerShapes(); return; }
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using (InferenceMode.Enter())
        {
            var image = new Tensor<T>(new[] { 1, _channels, _height, _width });
            _image.Forward(image);
            var frame = _propagation.EncodeKey(image);
            var c = _propagation.Configuration;
            var hidden = new Tensor<T>(new[] { 1, c.HiddenDim, frame.Height, frame.Width });
            var (values, reinforced) = _propagation.EncodeValue(frame, new Tensor<T>(new[] { 1, _height, _width }), hidden);
            _propagation.Decode(frame, values, reinforced);
        }
        _lazyShapesResolved = true;
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => _image is null ? base.GetNamedLayerActivations(input) : ObservedLayerActivations(input.Rank == 4 ? input : AddBatchDimension(input));

    /// <summary>
    /// Collects metadata describing this model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "DEVA" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "ModelSize", _options.ModelSize.ToString() }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateOptimizerForClone()
    {
        // Reads through the base's Optimizer property rather than the raw field, so the lazily
        // created default is resolved here exactly as the eagerly assigned one used to be.
        if (Optimizer?.GetOptions() is AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> options)
        {
            return new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
                null,
                new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>(options));
        }

        // Unknown custom optimizers cannot safely share mutable moment state with a
        // clone. Fall back to the model's fresh default; builder-level configuration
        // can still install any optimizer on the cloned model before training.
        return null;
    }

    #region IVideoSegmentation Implementation
    // DEVA (Cheng et al. 2023) decouples the task: the image-level model segments each frame, and the class-agnostic
    // temporal propagation model (XMem-style memory reading with the anisotropic L2 affinity, a sensory memory and a
    // mask decoder) carries the tracked segments from frame to frame. Every MergeEvery frames the two are integrated:
    // propagated and new segments are associated by IoU, matched pairs merge, new segments start new objects, and
    // segments unmatched for MaxMissedMerges integrations are deleted. The frame counter, tracked-id list and
    // initialized flag live on VideoSegmentationBase. In ONNX mode the exported network's output stands in for both
    // models: its features are the memory key and the masks themselves are the memory values.
    [Scratch]
    private readonly List<Tensor<T>> _memoryKeys = [];
    [Scratch]
    private readonly List<Tensor<T>> _memoryShrinkage = [];
    [Scratch]
    private readonly List<Tensor<T>> _memoryValues = [];
    [Scratch]
    private Tensor<T>? _hidden;
    private List<int> _objectIds = [];
    private List<int> _missedMerges = [];
    private int _nextObjectId = 1;
    private int _maskHeight;
    private int _maskWidth;
    [Scratch]
    private readonly Dictionary<int, Tensor<T>> _corrections = [];

    /// <summary>Memory value rows per object: the propagation model's value width, or 1 in ONNX mode.</summary>
    private int ValueRows => _propagation?.Configuration.ValueDim ?? 1;

    /// <summary>
    /// Runs both models once on <paramref name="frame"/>: the propagation model's key-encoder features (null in ONNX
    /// mode), the memory key <c>[Ck, h*w]</c> and the image-level scores <c>[K, H, W]</c>.
    /// </summary>
    private (DEVAFrameFeatures<T>? Features, Tensor<T> Key, Tensor<T> Logits, int Height, int Width) EncodeFrame(Tensor<T> frame)
    {
        if (frame is null) throw new ArgumentNullException(nameof(frame));
        var batched = frame.Rank == 4 ? frame : AddBatchDimension(frame);
        using var noGrad = new NoGradScope<T>();
        if (_useNativeMode && _image is not null && _propagation is not null)
        {
            var scores = Forward(batched);
            var features = _propagation.EncodeKey(batched);
            int h = features.Height, w = features.Width;
            var key = Engine.Reshape(features.Key, new[] { features.Key.Shape[1], h * w });
            return (features, key, Engine.Reshape(scores, new[] { scores.Shape[1], scores.Shape[2], scores.Shape[3] }), h, w);
        }

        var logits = _useNativeMode ? Forward(batched) : PredictOnnx(batched);
        if (logits.Rank == 3) logits = AddBatchDimension(logits);
        int ck = logits.Shape[1], kh = logits.Shape[2], kw = logits.Shape[3];
        var unbatched = Engine.Reshape(logits, new[] { ck, kh, kw });
        return (null, Engine.Reshape(logits, new[] { ck, kh * kw }), unbatched, kh, kw);
    }

    /// <inheritdoc/>
    protected override void InitializeTrackingInternal(Tensor<T> frame, Tensor<T> masks, int[] objectIds)
    {
        _options.Validate(); // the options are mutable after construction
        var objectMasks = Common.VideoTrackingOps.AsObjectMasks(masks, nameof(masks));
        if (objectMasks.Shape[0] != objectIds.Length)
            throw new ArgumentException($"Give one mask per object ({objectIds.Length}).", nameof(masks));
        _maskHeight = objectMasks.Shape[1];
        _maskWidth = objectMasks.Shape[2];
        var encoded = EncodeFrame(frame);
        _memoryKeys.Clear();
        _memoryShrinkage.Clear();
        _memoryValues.Clear();
        _corrections.Clear();
        _hidden = null;
        _objectIds = objectIds.ToList();
        _missedMerges = objectIds.Select(_ => 0).ToList();
        _nextObjectId = objectIds.Length == 0 ? 1 : objectIds.Max() + 1;
        AddToMemory(encoded.Features, encoded.Key, objectMasks, encoded.Height, encoded.Width);
    }

    /// <summary>
    /// Stores a frame in the working memory: its key, shrinkage and the value encoder's values of the object masks
    /// (which also reinforce the sensory memory); in ONNX mode the masks downsampled to the key grid.
    /// </summary>
    private void AddToMemory(DEVAFrameFeatures<T>? features, Tensor<T> key, Tensor<T> objectMasks, int h, int w)
    {
        int o = objectMasks.Shape[0];
        using var noGrad = new NoGradScope<T>();
        if (features is not null && _propagation is not null)
        {
            var c = _propagation.Configuration;
            _hidden ??= new Tensor<T>(new[] { o, c.HiddenDim, h, w });
            Tensor<T> values;
            if (o > 0)
            {
                var masks = Common.VideoTrackingOps.Resize(objectMasks, features.FrameHeight, features.FrameWidth, InterpolateMode.Bilinear);
                (values, _hidden) = _propagation.EncodeValue(features, masks, _hidden);
                values = Engine.Reshape(values, new[] { o * c.ValueDim, h * w });
            }
            else
            {
                values = new Tensor<T>(new[] { 0, h * w });
            }
            _memoryKeys.Add(key);
            _memoryShrinkage.Add(Engine.Reshape(features.Shrinkage, new[] { 1, h * w }));
            _memoryValues.Add(values);
        }
        else
        {
            var values = Common.VideoTrackingOps.Resize(objectMasks, h, w, InterpolateMode.Area);
            _memoryKeys.Add(key);
            _memoryValues.Add(Engine.Reshape(values, new[] { o, h * w }));
        }

        // T_max frames at most; the first frame (the user's annotation) is never dropped.
        if (_memoryKeys.Count > _options.MaxMemoryFrames && _memoryKeys.Count > 1)
        {
            _memoryKeys.RemoveAt(1);
            _memoryValues.RemoveAt(1);
            if (_memoryShrinkage.Count > 1) _memoryShrinkage.RemoveAt(1);
        }
    }

    /// <summary>
    /// Plain-L2 memory reading (see <see cref="Common.VideoTrackingOps.ReadMemory{T}"/>), the ONNX-mode readout.
    /// </summary>
    /// <returns>Object probabilities <c>[O, h*w]</c> read from the memory values.</returns>
    internal static Tensor<T> ReadMemory(Tensor<T> memoryKeys, Tensor<T> memoryValues, Tensor<T> queryKey, int topK)
        => Common.VideoTrackingOps.ReadMemory(memoryKeys, memoryValues, queryKey, topK);

    /// <summary>
    /// XMem's soft aggregation: the background probability is <c>prod_o (1 - p_o)</c>, and background plus objects
    /// are renormalized with a softmax over their clamped logits <c>log(p / (1 - p))</c>.
    /// </summary>
    /// <returns>Logits <c>[O + 1, h, w]</c>, background first.</returns>
    internal static Tensor<T> AggregateLogits(Tensor<T> probabilities, int h, int w)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int o = probabilities.Shape[0];
        // XMem clamps to [1e-7, 1 - 1e-7]. Half rounds 1 - 1e-7 to 1 (and the logit to +inf), so the bounds are the
        // nearest values T holds strictly inside (0, 1).
        var low = Common.MaskClassificationOps.PositiveTolerance<T>(1e-7);
        var high = Common.MaskClassificationOps.BelowOne<T>(1e-7);
        var clamped = engine.TensorClamp(probabilities, low, high);
        var background = engine.TensorExp(engine.ReduceSum(engine.TensorLog(engine.ScalarMinusTensor(ops.One, clamped)), new[] { 0 }, true));
        var all = engine.TensorClamp(engine.TensorConcatenate(new[] { background, clamped }, 0), low, high);
        var logits = engine.TensorLog(engine.TensorDivide(all, engine.ScalarMinusTensor(ops.One, all)));
        return engine.Reshape(logits, new[] { o + 1, h, w });
    }

    /// <inheritdoc/>
    protected override VideoSegmentationResult<T> PropagateToFrameInternal(Tensor<T> frame, int frameIndex)
    {
        _options.Validate();
        var (features, key, logits, h, w) = EncodeFrame(frame);
        int hm = _maskHeight, wm = _maskWidth;
        int o = _objectIds.Count;
        using var noGrad = new NoGradScope<T>();

        // Temporal propagation: memory reading, (the mask decoder,) soft aggregation, resizing to the mask grid.
        Tensor<T> probabilities;
        Tensor<T>? nextHidden = null;
        if (o > 0)
        {
            Tensor<T> aggregated;
            if (features is not null && _propagation is not null && _hidden is not null)
            {
                var c = _propagation.Configuration;
                var read = _propagation.ReadMemory(Engine.TensorConcatenate(_memoryKeys.ToArray(), 1),
                    Engine.TensorConcatenate(_memoryShrinkage.ToArray(), 1), Engine.TensorConcatenate(_memoryValues.ToArray(), 1),
                    features, _options.MemoryTopK);
                var (objectLogits, hidden) = _propagation.Decode(features, Engine.Reshape(read, new[] { o, c.ValueDim, h, w }), _hidden);
                // Committed only once the frame's corrections are validated, so a rejected call leaves the state as it was.
                nextHidden = hidden;
                int height = objectLogits.Shape[1], width = objectLogits.Shape[2];
                aggregated = AggregateLogits(Engine.Reshape(Engine.Sigmoid(objectLogits), new[] { o, height * width }), height, width);
            }
            else
            {
                var read = ReadMemory(
                    Engine.TensorConcatenate(_memoryKeys.ToArray(), 1), Engine.TensorConcatenate(_memoryValues.ToArray(), 1),
                    key, _options.MemoryTopK);
                aggregated = AggregateLogits(read, h, w);
            }
            var softmax = Engine.TensorSoftmax(Common.VideoTrackingOps.Resize(aggregated, hm, wm, InterpolateMode.Bilinear), 0);
            probabilities = Engine.TensorSlice(softmax, new[] { 1, 0, 0 }, new[] { o, hm, wm });
        }
        else
        {
            probabilities = new Tensor<T>(new[] { 0, hm, wm });
        }

        bool merge = _options.MergeEvery > 0 && frameIndex % _options.MergeEvery == 0;
        var corrected = ApplyCorrections(ref probabilities);
        if (nextHidden is not null) _hidden = nextHidden;
        if (merge)
        {
            probabilities = Integrate(probabilities, logits, corrected);
        }

        if (merge || corrected.Count > 0)
        {
            RemapMemory();
            AddToMemory(features, key, probabilities, h, w);
        }

        _trackedObjectIds = [.. _objectIds];
        var (confidences, visible) = Common.VideoTrackingOps.Statistics(probabilities);
        return new VideoSegmentationResult<T>
        {
            Masks = probabilities,
            ObjectIds = _objectIds.ToArray(),
            Confidences = confidences,
            FrameIndex = frameIndex,
            IsVisible = visible
        };
    }

    /// <summary>Replaces the masks of corrected objects with their correction masks.</summary>
    /// <returns>The ids of the objects whose correction was applied this frame.</returns>
    private HashSet<int> ApplyCorrections(ref Tensor<T> probabilities)
    {
        var correctedIds = new HashSet<int>();
        if (_corrections.Count == 0) return correctedIds;
        int o = _objectIds.Count, hm = _maskHeight, wm = _maskWidth;
        var rows = new Tensor<T>[o];
        for (int i = 0; i < o; i++)
        {
            if (_corrections.TryGetValue(_objectIds[i], out var correction))
            {
                if (correction.Rank != 2 || correction.Shape[0] != hm || correction.Shape[1] != wm)
                {
                    // The rejected correction is dropped first: left queued, it threw again on every later frame.
                    _corrections.Remove(_objectIds[i]);
                    throw new ArgumentException($"A correction mask must be [{hm}, {wm}].");
                }
                rows[i] = Engine.Reshape(correction, new[] { 1, hm, wm });
                correctedIds.Add(_objectIds[i]);
            }
            else
            {
                rows[i] = Engine.TensorSlice(probabilities, new[] { i, 0, 0 }, new[] { 1, hm, wm });
            }
        }

        _corrections.Clear();
        if (correctedIds.Count > 0) probabilities = Engine.TensorConcatenate(rows, 0);
        return correctedIds;
    }

    // Row of each current object in the memory values: its previous row, or -1 for a new object.
    private int[] _memoryRows = Array.Empty<int>();

    /// <summary>
    /// Rewrites every memory frame's values, and the sensory memory, for the current object list (new objects read
    /// zeros). Each object owns <see cref="ValueRows"/> consecutive value rows.
    /// </summary>
    private void RemapMemory()
    {
        int o = _objectIds.Count, group = ValueRows;
        if (_memoryRows.Length == 0 && _memoryValues.Count > 0 && _memoryValues[0].Shape[0] == o * group) return;
        for (int f = 0; f < _memoryValues.Count; f++)
            _memoryValues[f] = RemapRows(_memoryValues[f], group);
        if (_hidden is not null)
        {
            int d = _hidden.Shape[1], h = _hidden.Shape[2], w = _hidden.Shape[3];
            var flat = RemapRows(Engine.Reshape(_hidden, new[] { _hidden.Shape[0], d * h * w }), 1);
            _hidden = Engine.Reshape(flat, new[] { o, d, h, w });
        }

        _memoryRows = Array.Empty<int>();
    }

    /// <summary>The rows of <paramref name="values"/> <c>[O * group, M]</c> for the current objects, zeros for new ones.</summary>
    private Tensor<T> RemapRows(Tensor<T> values, int group)
    {
        int o = _objectIds.Count, m = values.Shape[1];
        if (o == 0) return new Tensor<T>(new[] { 0, m });
        var rows = new Tensor<T>[o];
        for (int i = 0; i < o; i++)
        {
            rows[i] = i < _memoryRows.Length && _memoryRows[i] >= 0
                ? Engine.TensorSlice(values, new[] { _memoryRows[i] * group, 0 }, new[] { group, m })
                : new Tensor<T>(new[] { group, m });
        }
        return Engine.TensorConcatenate(rows, 0);
    }

    /// <summary>
    /// Integrates the propagated segments with the image-level segmentation of this frame (Cheng et al. 2023,
    /// Sec. 3.3). Propagated hard masks (argmax over background and objects) and new segments (the connected
    /// components of each class of the image-level argmax, background class 0 excluded; of the sigmoid foreground
    /// when there is one class) are associated where their IoU exceeds <see cref="DEVAOptions.AssociationIoUThreshold"/>; matched pairs
    /// become their union, unmatched new segments start new objects, and an object unmatched for
    /// <see cref="DEVAOptions.MaxMissedMerges"/> integrations in a row is deleted. Overlaps are resolved in
    /// favour of smaller segments (rendered by descending area). An object corrected on this frame keeps its
    /// correction mask unchanged: it is not unioned with its matched proposal, its miss count resets, and it is
    /// painted last so no proposal overwrites it.
    /// </summary>
    /// <returns>The integrated hard masks <c>[O', H, W]</c>.</returns>
    private Tensor<T> Integrate(Tensor<T> probabilities, Tensor<T> logits, HashSet<int> correctedIds)
    {
        int hm = _maskHeight, wm = _maskWidth, plane = hm * wm, o = _objectIds.Count, k = logits.Shape[0];
        var propagated = HardMasks(probabilities, o, plane);                                              // [O, HW] int
        var proposals = ProposalMasks(Common.VideoTrackingOps.Resize(logits, hm, wm, InterpolateMode.Bilinear), k, plane);
        int p = proposals.Shape[0];

        var matchOfObject = new int[o];
        var proposalMatched = new bool[p];
        for (int i = 0; i < o; i++) matchOfObject[i] = -1;
        if (o > 0 && p > 0)
        {
            int[] matches = Engine.TensorGreaterThan(
                Iou(propagated, proposals), NumOps.FromDouble(_options.AssociationIoUThreshold)).Cast<int>().ToArray();
            for (int i = 0; i < o; i++)
            {
                for (int j = 0; j < p; j++)
                {
                    if (matches[i * p + j] == 0 || proposalMatched[j] || matchOfObject[i] >= 0) continue;
                    matchOfObject[i] = j;
                    proposalMatched[j] = true;
                }
            }
        }

        var segments = new List<Tensor<int>>();
        var ids = new List<int>();
        var missed = new List<int>();
        var memoryRows = new List<int>();
        for (int i = 0; i < o; i++)
        {
            var mask = Engine.Reshape(Engine.TensorSlice(propagated, new[] { i, 0 }, new[] { 1, plane }), new[] { plane });
            int misses = 0;
            bool isCorrected = correctedIds.Contains(_objectIds[i]); // the correction is authoritative this frame
            if (!isCorrected && matchOfObject[i] >= 0)
            {
                var proposal = Engine.Reshape(Engine.TensorSlice(proposals, new[] { matchOfObject[i], 0 }, new[] { 1, plane }), new[] { plane });
                mask = Engine.TensorSubtract(Engine.TensorAdd(mask, proposal), Engine.TensorMultiply(mask, proposal));
            }
            else if (!isCorrected)
            {
                misses = _missedMerges[i] + 1;
                if (misses >= _options.MaxMissedMerges) continue;
            }

            segments.Add(mask);
            ids.Add(_objectIds[i]);
            missed.Add(misses);
            memoryRows.Add(i);
        }

        for (int j = 0; j < p; j++)
        {
            if (proposalMatched[j] || ids.Count >= _maxTrackedObjects) continue;
            segments.Add(Engine.Reshape(Engine.TensorSlice(proposals, new[] { j, 0 }, new[] { 1, plane }), new[] { plane }));
            ids.Add(_nextObjectId++);
            missed.Add(0);
            memoryRows.Add(-1);
        }

        _objectIds = ids;
        _missedMerges = missed;
        _memoryRows = memoryRows.ToArray();
        if (segments.Count == 0) return new Tensor<T>(new[] { 0, hm, wm });

        // Smaller segments win overlaps: paint in descending area order, corrected objects last so they keep
        // every pixel of their correction.
        var stacked = Engine.TensorStack(segments.ToArray(), 0);                                           // [S, HW]
        int[] byArea = Common.MaskClassificationOps.DescendingOrder(Engine.ReduceSum(stacked, new[] { 1 }, false));
        var order = byArea.Where(s => !correctedIds.Contains(ids[s])).Concat(byArea.Where(s => correctedIds.Contains(ids[s])));
        var owner = new Tensor<int>(new[] { plane });
        foreach (int s in order)
        {
            var mask = Engine.Reshape(Engine.TensorSlice(stacked, new[] { s, 0 }, new[] { 1, plane }), new[] { plane });
            owner = Engine.TensorAdd(Engine.TensorMultiply(owner, Engine.ScalarMinusTensor(1, mask)), Engine.TensorMultiplyScalar(mask, s + 1));
        }

        int count = segments.Count;
        var oneHot = Engine.TensorPermute(Engine.TensorOneHot<T>(owner, count + 1), new[] { 1, 0 });
        return Engine.Reshape(Engine.TensorSlice(oneHot, new[] { 1, 0 }, new[] { count, plane }), new[] { count, hm, wm });
    }

    /// <summary>Hard object masks <c>[O, HW]</c> (int): each pixel goes to the argmax of background and objects.</summary>
    private Tensor<int> HardMasks(Tensor<T> probabilities, int o, int plane)
    {
        if (o == 0) return new Tensor<int>(new[] { 0, plane });
        var flat = Engine.Reshape(probabilities, new[] { o, plane });
        var background = Engine.ScalarMinusTensor(NumOps.One, Engine.ReduceSum(flat, new[] { 0 }, true));
        var owner = Engine.TensorArgMax(Engine.TensorConcatenate(new[] { background, flat }, 0), 0);     // [HW]
        var oneHot = Engine.TensorPermute(Engine.TensorOneHot<int>(owner, o + 1), new[] { 1, 0 });
        return Engine.TensorSlice(oneHot, new[] { 1, 0 }, new[] { o, plane });
    }

    /// <summary>The image-level segments <c>[P, HW]</c> (int) of upsampled logits <c>[K, H, W]</c>.</summary>
    /// <remarks>
    /// One row per 4-connected component of each class region (the sigmoid foreground when there is one class),
    /// not one row per class: two disjoint objects of one class are separate segments, so each can associate with
    /// its own tracked object instead of both scoring the IoU of their union.
    /// </remarks>
    private Tensor<int> ProposalMasks(Tensor<T> logits, int k, int plane)
    {
        var flat = Engine.Reshape(logits, new[] { k, plane });
        Tensor<int> candidates;
        if (k == 1)
        {
            // Native scores are probabilities (semantic inference); ONNX outputs are logits.
            candidates = Engine.TensorGreaterThan(flat, _image is null ? NumOps.Zero : NumOps.FromDouble(0.5)).Cast<int>();
        }
        else
        {
            var oneHot = Engine.TensorPermute(Engine.TensorOneHot<int>(Engine.TensorArgMax(flat, 0), k), new[] { 1, 0 });
            candidates = Engine.TensorSlice(oneHot, new[] { 1, 0 }, new[] { k - 1, plane });
        }

        int classes = candidates.Shape[0];
        int[] cells = candidates.ToArray();
        var segments = new List<int[]>();
        var label = new int[plane];
        var stack = new Stack<int>();
        for (int c = 0; c < classes; c++)
        {
            Array.Clear(label, 0, plane);
            int offset = c * plane;
            for (int start = 0; start < plane; start++)
            {
                if (cells[offset + start] == 0 || label[start] != 0) continue;
                var segment = new int[plane];
                label[start] = 1;
                stack.Push(start);
                while (stack.Count > 0)
                {
                    int q = stack.Pop();
                    segment[q] = 1;
                    int row = q / _maskWidth, col = q % _maskWidth;
                    if (row > 0) Visit(q - _maskWidth);
                    if (row < _maskHeight - 1) Visit(q + _maskWidth);
                    if (col > 0) Visit(q - 1);
                    if (col < _maskWidth - 1) Visit(q + 1);
                }

                segments.Add(segment);
            }

            void Visit(int q)
            {
                if (cells[offset + q] == 0 || label[q] != 0) return;
                label[q] = 1;
                stack.Push(q);
            }
        }

        var result = new int[segments.Count * plane];
        for (int i = 0; i < segments.Count; i++) Array.Copy(segments[i], 0, result, i * plane, plane);
        return new Tensor<int>(result, new[] { segments.Count, plane });
    }

    /// <summary>IoU matrix <c>[A, B]</c> of binary masks <c>[A, HW]</c> and <c>[B, HW]</c> (int).</summary>
    /// <remarks>
    /// Intersections and areas are counted in int and divided in double, converting only the ratio to T: as a
    /// matrix product, a sum or a division in T, Half stops counting exactly at 2048, so two 3000-pixel masks
    /// sharing 3000 pixels would score against the wrong counts.
    /// </remarks>
    internal static Tensor<T> Iou(Tensor<int> a, Tensor<int> b)
    {
        var engine = AiDotNetEngine.Current;
        int na = a.Shape[0], nb = b.Shape[0];
        var intersection = engine.TensorMatMul(a, engine.TensorTranspose(b));
        var areaA = engine.TensorBroadcastTo(engine.ReduceSum(a, new[] { 1 }, true), new[] { na, nb });
        var areaB = engine.TensorBroadcastTo(engine.Reshape(engine.ReduceSum(b, new[] { 1 }, false), new[] { 1, nb }), new[] { na, nb });
        var union = engine.TensorClampMin(engine.TensorSubtract(engine.TensorAdd(areaA, areaB), intersection), 1);
        return engine.TensorDivide(intersection.Cast<double>(), union.Cast<double>()).Cast<T>();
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
        _memoryKeys.Clear();
        _memoryShrinkage.Clear();
        _memoryValues.Clear();
        _hidden = null;
        _objectIds = [];
        _missedMerges = [];
        _memoryRows = Array.Empty<int>();
        _nextObjectId = 1;
        _corrections.Clear();
    }
    #endregion
}

/// <summary>
/// DEVA's configuration: the image-level model (Mask2Former on the shared network) and the class-agnostic temporal
/// propagation model.
/// </summary>
internal sealed record DEVAConfiguration
{
    public Common.Mask2FormerNetworkConfiguration Image { get; init; } = new();

    public DEVAPropagationConfiguration Propagation { get; init; } = new();

    public long ParameterCount() => Image.ParameterCount() + Propagation.ParameterCount();

    public long BatchNormStatistics() => Image.BatchNormStatistics() + Propagation.BatchNormStatistics();
}

/// <summary>
/// DEVA's temporal propagation model (hkchengrex/Tracking-Anything-with-DEVA, <c>deva/model/network.py</c>, built on
/// XMem): a ResNet-50 key encoder up to <c>layer3</c> (f4, f8, f16), the key projection (key, shrinkage, selection), a
/// ResNet-18 value encoder on image + mask + other objects (5 channels) up to <c>layer3</c> fused with f16 (CBAM
/// fusion block), the sensory memory (64 channels, GRU-style updates) and the mask decoder (fusion block, two
/// upsampling blocks, 3x3 prediction). Key 64, value 512.
/// </summary>
internal sealed record DEVAPropagationConfiguration
{
    public ResNetVariant KeyEncoder { get; init; } = ResNetVariant.ResNet50;

    public ResNetVariant ValueEncoder { get; init; } = ResNetVariant.ResNet18;

    /// <summary>The image's channel count: the key encoder reads the image, the value encoder the image and two mask
    /// channels (the object's mask and the other objects' combined mask).</summary>
    public int ImageChannels { get; init; } = 3;

    public int KeyDim { get; init; } = 64;

    public int ValueDim { get; init; } = 512;

    /// <summary>GroupNorm instead of CBAM's spatial-attention BatchNorm (<see cref="DEVAOptions.UseGroupNormalization"/>),
    /// for single-frame training batches; the reference uses BatchNorm.</summary>
    public bool GroupNormalization { get; init; }

    public int HiddenDim { get; init; } = 64;

    /// <summary>The decoder's fusion width at 1/16 (XMem: 512).</summary>
    public int DecoderDim { get; init; } = 512;

    /// <summary>The upsampling blocks' width (XMem: 256).</summary>
    public int UpDim { get; init; } = 256;

    /// <summary>The key encoder's f4, f8 and f16 widths.</summary>
    public int[] KeyChannels => Truncated(KeyEncoder).Channels;

    /// <summary>The value encoder's <c>layer3</c> width.</summary>
    public int ValueChannels => Truncated(ValueEncoder).Channels[2];

    public long ParameterCount()
    {
        int[] f = KeyChannels;
        long total = Truncated(KeyEncoder).Parameters(ImageChannels) + Truncated(ValueEncoder).Parameters(ImageChannels + 2);
        total += 2 * Conv(f[2], KeyDim, 3) + Conv(f[2], 1, 3);                                        // key projection
        total += FusionBlock(f[2], ValueChannels, ValueDim, ValueDim) + Conv(ValueDim + HiddenDim, 3 * HiddenDim, 3); // value encoder
        total += FusionBlock(f[2], ValueDim + HiddenDim, DecoderDim, DecoderDim);                     // decoder
        total += Conv(DecoderDim, UpDim, 1) + Conv(UpDim, UpDim, 1) + Conv(UpDim + 1, UpDim, 1) + Conv(UpDim + HiddenDim, 3 * HiddenDim, 3);
        total += Conv(f[1], DecoderDim, 3) + ResBlock(DecoderDim, UpDim) + Conv(f[0], UpDim, 3) + ResBlock(UpDim, UpDim);
        return total + Conv(UpDim, 1, 3);
    }

    /// <summary>BatchNorm running statistics (PyTorch buffers, in the library layers' parameter vector).</summary>
    public long BatchNormStatistics()
        => Truncated(KeyEncoder).BatchNormStatistics + Truncated(ValueEncoder).BatchNormStatistics + (GroupNormalization ? 0 : 2 * 2);

    internal static long Conv(long input, long output, int kernel, bool bias = true) => input * output * kernel * kernel + (bias ? output : 0);

    internal static long ResBlock(long input, long output)
        => Conv(input, output, 3) + Conv(output, output, 3) + (input == output ? 0 : Conv(input, output, 3));

    internal static long Cbam(long c)
    {
        long r = Math.Max(1, c / 16);
        return (c * r + r) + (r * c + c) + 2 * 49 + 2;
    }

    internal static long FusionBlock(long x, long g, long mid, long output) => ResBlock(x + g, mid) + Cbam(mid) + ResBlock(mid, output);

    private static (int[] Channels, Func<int, long> Parameters, long BatchNormStatistics) Truncated(ResNetVariant variant)
    {
        var blocks = ResNetTrunkConfiguration.BlockCountsOf(variant);
        bool bottleneck = variant is not (ResNetVariant.ResNet18 or ResNetVariant.ResNet34);
        int expansion = bottleneck ? 4 : 1;
        var widths = new[] { 64, 128, 256 };
        long layers = 0, norms = 64, inputs = 64;
        for (int s = 0; s < 3; s++)
        {
            long w = widths[s], o = expansion * w;
            for (int b = 0; b < blocks[s]; b++)
            {
                layers += bottleneck ? inputs * w + 9 * w * w + w * o : 9 * inputs * w + 9 * w * o;
                norms += bottleneck ? 2 * w + o : w + o;
                if (b == 0 && (s > 0 || inputs != o))
                {
                    layers += inputs * o;
                    norms += o;
                }
                inputs = o;
            }
        }
        long body = layers + 2 * norms;
        return (widths.Select(w => w * expansion).ToArray(), channels => channels * 64L * 49 + body, 2 * norms);
    }
}

/// <summary>One frame through the propagation model's key encoder: its features, key, shrinkage and selection.
/// <paramref name="Image"/> is the padded frame; the frame itself is <paramref name="FrameHeight"/> x <paramref name="FrameWidth"/>.</summary>
internal sealed record DEVAFrameFeatures<T>(Tensor<T> Image, int FrameHeight, int FrameWidth, Tensor<T> F4, Tensor<T> F8, Tensor<T> F16,
    Tensor<T> Key, Tensor<T> Shrinkage, Tensor<T> Selection)
{
    public int Height => F16.Shape[2];

    public int Width => F16.Shape[3];
}

/// <summary>DEVA's temporal propagation network (see <see cref="DEVAPropagationConfiguration"/>).</summary>
internal sealed class DEVAPropagationNetwork<T>
{
    private readonly IEngine _engine;
    private readonly AiDotNet.ComputerVision.Detection.Backbones.ResNet<T> _keyEncoder;
    private readonly AiDotNet.ComputerVision.Detection.Backbones.ResNet<T> _valueEncoder;
    private readonly ConvolutionalLayer<T> _keyProjection;
    private readonly ConvolutionalLayer<T> _shrinkageProjection;
    private readonly ConvolutionalLayer<T> _selectionProjection;
    private readonly FusionBlock _valueFuser;
    private readonly ConvolutionalLayer<T> _hiddenReinforce;
    private readonly FusionBlock _decoderFuser;
    private readonly ConvolutionalLayer<T> _g16;
    private readonly ConvolutionalLayer<T> _g8;
    private readonly ConvolutionalLayer<T> _g4;
    private readonly ConvolutionalLayer<T> _hiddenUpdate;
    private readonly ConvolutionalLayer<T> _skip8;
    private readonly ResBlock _up8;
    private readonly ConvolutionalLayer<T> _skip4;
    private readonly ResBlock _up4;
    private readonly ConvolutionalLayer<T> _prediction;

    /// <param name="random">The owner's seeded stream, which seeds the key and value encoders' initialization.</param>
    public DEVAPropagationNetwork(IEngine engine, List<LayerBase<T>> layers, DEVAPropagationConfiguration c, Random random)
    {
        _engine = engine;
        Configuration = c;
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        ConvolutionalLayer<T> Conv(int input, int output, int kernel, bool bias = true)
            => Own(ConvolutionalLayer<T>.WithInputDepth(input, output, kernel, 1, kernel / 2,
                biasMode: bias ? Enums.BiasMode.Auto : Enums.BiasMode.Never));
        ResBlock Res(int input, int output)
            => new(Conv(input, output, 3), Conv(output, output, 3), input == output ? null : Conv(input, output, 3));
        FusionBlock Fusion(int x, int g, int mid, int output)
        {
            var block1 = Res(x + g, mid);
            int r = Math.Max(1, mid / 16);
            var gate1 = Own(new DenseLayer<T>(r, (IActivationFunction<T>)new AiDotNet.ActivationFunctions.ReLUActivation<T>()));
            var gate2 = Own(new DenseLayer<T>(mid));
            var spatial = Conv(2, 1, 7, bias: false);
            LayerBase<T> spatialNorm = c.GroupNormalization
                ? Own(new GroupNormalizationLayer<T>(1, 1, 1e-5))
                : Own(new BatchNormalizationLayer<T>(1, 1e-5, 0.99));
            return new FusionBlock(block1, gate1, gate2, spatial, spatialNorm, Res(mid, output));
        }

        // The encoders are nested models: left unseeded, their construction initialized the trunks (and reset the
        // layer seed scope the convolutions after them draw from) from an unseeded generator, so two builds of a
        // seeded DEVA differed. They draw their seeds from the owner's seeded stream, as the image model's backbone does.
        _keyEncoder = new AiDotNet.ComputerVision.Detection.Backbones.ResNet<T>(
            new AiDotNet.ComputerVision.Detection.Backbones.ResNetBackboneOptions { Variant = c.KeyEncoder, InChannels = c.ImageChannels, Seed = random.Next() });
        layers.AddRange(_keyEncoder.Trunk.LayersThrough(3));
        _valueEncoder = new AiDotNet.ComputerVision.Detection.Backbones.ResNet<T>(
            new AiDotNet.ComputerVision.Detection.Backbones.ResNetBackboneOptions { Variant = c.ValueEncoder, InChannels = c.ImageChannels + 2, Seed = random.Next() });
        layers.AddRange(_valueEncoder.Trunk.LayersThrough(3));

        int[] f = c.KeyChannels;
        _keyProjection = Conv(f[2], c.KeyDim, 3);
        _shrinkageProjection = Conv(f[2], 1, 3);
        _selectionProjection = Conv(f[2], c.KeyDim, 3);
        _valueFuser = Fusion(f[2], c.ValueChannels, c.ValueDim, c.ValueDim);
        _hiddenReinforce = Conv(c.ValueDim + c.HiddenDim, 3 * c.HiddenDim, 3);
        _decoderFuser = Fusion(f[2], c.ValueDim + c.HiddenDim, c.DecoderDim, c.DecoderDim);
        _g16 = Conv(c.DecoderDim, c.UpDim, 1);
        _g8 = Conv(c.UpDim, c.UpDim, 1);
        _g4 = Conv(c.UpDim + 1, c.UpDim, 1);
        _hiddenUpdate = Conv(c.UpDim + c.HiddenDim, 3 * c.HiddenDim, 3);
        _skip8 = Conv(f[1], c.DecoderDim, 3);
        _up8 = Res(c.DecoderDim, c.UpDim);
        _skip4 = Conv(f[0], c.UpDim, 3);
        _up4 = Res(c.UpDim, c.UpDim);
        _prediction = Conv(c.UpDim, 1, 3);
    }

    public DEVAPropagationConfiguration Configuration { get; }

    /// <summary>The key encoder and key projection on a frame <c>[1, C, H, W]</c>.</summary>
    /// <remarks>The frame is padded to multiples of 16, and <see cref="Decode"/> cuts the padding off again. Without it, a
    /// frame of another size is resized by a factor other than 16 on the way back, which shifts the mask. The paper doesn't
    /// say how such frames are handled; this follows XMem, on which the model builds.</remarks>
    public DEVAFrameFeatures<T> EncodeKey(Tensor<T> image)
    {
        int height = image.Shape[2], width = image.Shape[3];
        image = Common.VideoMaskOps.PadToStride(image);
        var features = _keyEncoder.Trunk.Forward(image, 3);
        var f16 = features[2];
        var shrinkage = _engine.TensorAddScalar(_engine.TensorSquare(_shrinkageProjection.Forward(f16)), MathHelper.GetNumericOperations<T>().One);
        var selection = _engine.Sigmoid(_selectionProjection.Forward(f16));
        return new DEVAFrameFeatures<T>(image, height, width, features[0], features[1], f16, _keyProjection.Forward(f16), shrinkage, selection);
    }

    /// <summary>
    /// The value encoder on the frame and its object masks <c>[O, H, W]</c> (at the frame's size): the memory values
    /// <c>[O, Cv, h, w]</c> and the reinforced sensory memory <c>[O, Ch, h, w]</c>.
    /// </summary>
    public (Tensor<T> Values, Tensor<T> Hidden) EncodeValue(DEVAFrameFeatures<T> frame, Tensor<T> masks, Tensor<T> hidden)
    {
        int o = masks.Shape[0], height = masks.Shape[1], width = masks.Shape[2];
        var mask = Common.VideoMaskOps.PadToStride(_engine.Reshape(masks, new[] { o, 1, height, width }));
        var all = _engine.TensorBroadcastTo(_engine.ReduceSum(mask, new[] { 0 }, true), mask.Shape.ToArray());
        var others = _engine.TensorSubtract(all, mask);
        var input = _engine.TensorConcatenate(new[] { PerObject(frame.Image, o), mask, others }, 1);    // [O, C + 2, H, W]
        var g = _valueEncoder.Trunk.Forward(input, 3)[2];
        g = _valueFuser.Forward(this, frame.F16, g);
        return (g, Gate(_hiddenReinforce.Forward(_engine.TensorConcatenate(new[] { g, hidden }, 1)), hidden));
    }

    /// <summary>
    /// The mask decoder: per-object logits <c>[O, H, W]</c> at the frame's size and the updated sensory memory, from
    /// the memory readout <c>[O, Cv, h, w]</c>.
    /// </summary>
    public (Tensor<T> Logits, Tensor<T> Hidden) Decode(DEVAFrameFeatures<T> frame, Tensor<T> readout, Tensor<T> hidden)
    {
        int o = readout.Shape[0];
        var g16 = _decoderFuser.Forward(this, frame.F16, _engine.TensorConcatenate(new[] { readout, hidden }, 1));
        var g8 = _up8.Forward(this, Upsample(PerObject(_skip8.Forward(frame.F8), o), g16));
        var g4 = _up4.Forward(this, Upsample(PerObject(_skip4.Forward(frame.F4), o), g8));
        var logits = _prediction.Forward(_engine.ReLU(g4));                                                // [O, 1, h4, w4]
        int h = g16.Shape[2], w = g16.Shape[3];
        var area = AiDotNet.Tensors.Engines.InterpolateMode.Area;
        var update = _engine.TensorAdd(_engine.TensorAdd(_g16.Forward(g16),
            _g8.Forward(_engine.Interpolate(g8, new[] { h, w }, area, false))),
            _g4.Forward(_engine.Interpolate(_engine.TensorConcatenate(new[] { g4, logits }, 1), new[] { h, w }, area, false)));
        var newHidden = Gate(_hiddenUpdate.Forward(_engine.TensorConcatenate(new[] { update, hidden }, 1)), hidden);
        var upsampled = _engine.Interpolate(logits, new[] { frame.Image.Shape[2], frame.Image.Shape[3] },
            AiDotNet.Tensors.Engines.InterpolateMode.Bilinear, false);
        var cropped = Common.VideoMaskOps.CropFromStride(upsampled, frame.FrameHeight, frame.FrameWidth);
        return (_engine.Reshape(cropped, new[] { o, frame.FrameHeight, frame.FrameWidth }), newHidden);
    }

    /// <summary>
    /// XMem's memory reading with the anisotropic L2 affinity: <c>S_ij = -s_i sum_c e_cj (k_ci - q_cj)^2 / sqrt(Ck)</c>
    /// (memory shrinkage <c>s</c>, query selection <c>e</c>), softmax over the memory (over the top <paramref name="topK"/>
    /// at inference, all of it in training), read out through the values <c>[O * Cv, N]</c>.
    /// </summary>
    /// <returns>The readout <c>[O * Cv, h * w]</c>.</returns>
    public Tensor<T> ReadMemory(Tensor<T> memoryKeys, Tensor<T> memoryShrinkage, Tensor<T> memoryValues,
        DEVAFrameFeatures<T> query, int? topK)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int ck = memoryKeys.Shape[0], n = memoryKeys.Shape[1], m = query.Height * query.Width, rows = memoryValues.Shape[0];
        var qk = _engine.Reshape(query.Key, new[] { ck, m });
        var qe = _engine.Reshape(query.Selection, new[] { ck, m });
        var keysByPixel = _engine.TensorTranspose(memoryKeys);                                             // [N, Ck]
        var squaredKeys = _engine.TensorSquare(keysByPixel);
        var shrinkage = _engine.Reshape(memoryShrinkage, new[] { n, 1 });
        var valuesByPixel = _engine.TensorTranspose(memoryValues);                                         // [N, O*Cv]
        var scale = ops.FromDouble(1.0 / Math.Sqrt(ck));
        int block = (int)Math.Max(1, Math.Min(m, Common.VideoTrackingOps.AffinityBlockElements / Math.Max(1, n)));
        var reads = new List<Tensor<T>>();
        for (int start = 0; start < m; start += block)
        {
            int width = Math.Min(block, m - start);
            var k = _engine.TensorSlice(qk, new[] { 0, start }, new[] { ck, width });
            var e = _engine.TensorSlice(qe, new[] { 0, start }, new[] { ck, width });
            var aSq = _engine.TensorMatMul(squaredKeys, e);                                                // [N, B]
            var twoAb = _engine.TensorMultiplyScalar(_engine.TensorMatMul(keysByPixel, _engine.TensorMultiply(k, e)), ops.FromDouble(2.0));
            var bSq = _engine.ReduceSum(_engine.TensorMultiply(e, _engine.TensorSquare(k)), new[] { 0 }, true); // [1, B]
            var similarity = _engine.TensorSubtract(_engine.TensorSubtract(twoAb, aSq), _engine.TensorBroadcastTo(bSq, new[] { n, width }));
            similarity = _engine.TensorMultiplyScalar(
                _engine.TensorMultiply(similarity, _engine.TensorBroadcastTo(shrinkage, new[] { n, width })), scale);
            if (topK is int kTop && kTop < n)
            {
                var top = _engine.TensorTopK(similarity, kTop, 0, out Tensor<int> selected);                // [k, B]
                var weights = _engine.TensorSoftmax(top, 0);
                var gathered = _engine.Reshape(
                    _engine.TensorIndexSelect(valuesByPixel, _engine.Reshape(selected, new[] { kTop * width }), 0),
                    new[] { kTop, width, rows });
                reads.Add(_engine.ReduceSum(_engine.TensorMultiply(gathered,
                    _engine.TensorBroadcastTo(_engine.Reshape(weights, new[] { kTop, width, 1 }), new[] { kTop, width, rows })),
                    new[] { 0 }, false));                                                                     // [B, O*Cv]
            }
            else
            {
                var weights = _engine.TensorSoftmax(similarity, 0);                                         // [N, B]
                reads.Add(_engine.TensorMatMul(_engine.TensorTranspose(weights), valuesByPixel));          // [B, O*Cv]
            }
        }
        var read = reads.Count == 1 ? reads[0] : _engine.TensorConcatenate(reads.ToArray(), 0);
        return _engine.TensorTranspose(read);
    }

    /// <summary>The per-object loss of propagating frame 0's masks to frame 1 (cross-entropy over the soft-aggregated
    /// background and objects), XMem's training objective without the bootstrapping.</summary>
    public Tensor<T> PropagationLoss(Tensor<T> frames, Tensor<T> masks)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int o = masks.Shape[1], height = masks.Shape[2], width = masks.Shape[3], hw = height * width;
        var c = Configuration;
        var first = EncodeKey(_engine.TensorSlice(frames, new[] { 0, 0, 0, 0 }, new[] { 1, frames.Shape[1], height, width }));
        var second = EncodeKey(_engine.TensorSlice(frames, new[] { 1, 0, 0, 0 }, new[] { 1, frames.Shape[1], height, width }));
        var firstMasks = _engine.Reshape(_engine.TensorSlice(masks, new[] { 0, 0, 0, 0 }, new[] { 1, o, height, width }), new[] { o, height, width });
        var hidden = new Tensor<T>(new[] { o, c.HiddenDim, first.Height, first.Width });
        var (values, reinforced) = EncodeValue(first, firstMasks, hidden);
        int h = first.Height, w = first.Width;
        var read = ReadMemory(_engine.Reshape(first.Key, new[] { c.KeyDim, h * w }), _engine.Reshape(first.Shrinkage, new[] { 1, h * w }),
            _engine.Reshape(values, new[] { o * c.ValueDim, h * w }), second, null);
        var (logits, _) = Decode(second, _engine.Reshape(read, new[] { o, c.ValueDim, h, w }), reinforced);
        var aggregated = DEVA<T>.AggregateLogits(_engine.Reshape(_engine.Sigmoid(logits), new[] { o, hw }), height, width);
        var logProbabilities = _engine.TensorLog(_engine.TensorClamp(_engine.TensorSoftmax(_engine.Reshape(aggregated, new[] { o + 1, hw }), 0),
            Common.MaskClassificationOps.PositiveTolerance<T>(1e-7), ops.One));
        var target = _engine.Reshape(_engine.TensorSlice(masks, new[] { 1, 0, 0, 0 }, new[] { 1, o, height, width }), new[] { o, hw });
        var background = _engine.ScalarMinusTensor(ops.One,
            _engine.TensorClamp(_engine.ReduceSum(target, new[] { 0 }, true), ops.Zero, ops.One));
        var oneHot = _engine.TensorConcatenate(new[] { background, target }, 0);                               // [O + 1, HW]
        return _engine.TensorMultiplyScalar(_engine.ReduceSum(_engine.TensorMultiply(oneHot, logProbabilities), new[] { 0, 1 }, false),
            ops.FromDouble(-1.0 / hw));
    }

    private Tensor<T> PerObject(Tensor<T> x, int o)
    {
        if (o == 1) return x;
        return _engine.TensorBroadcastTo(x, new[] { o, x.Shape[1], x.Shape[2], x.Shape[3] });
    }

    private Tensor<T> Upsample(Tensor<T> skip, Tensor<T> g)
        => _engine.TensorAdd(skip, _engine.Interpolate(g, new[] { skip.Shape[2], skip.Shape[3] }, AiDotNet.Tensors.Engines.InterpolateMode.Bilinear, false));

    /// <summary>XMem's sensory update: forget, update and candidate gates over <paramref name="values"/> <c>[O, 3 Ch, h, w]</c>.</summary>
    private Tensor<T> Gate(Tensor<T> values, Tensor<T> hidden)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int o = values.Shape[0], d = Configuration.HiddenDim, h = values.Shape[2], w = values.Shape[3];
        Tensor<T> Part(int i) => _engine.TensorSlice(values, new[] { 0, i * d, 0, 0 }, new[] { o, d, h, w });
        var forget = _engine.Sigmoid(Part(0));
        var update = _engine.Sigmoid(Part(1));
        var candidate = _engine.Tanh(Part(2));
        return _engine.TensorAdd(
            _engine.TensorMultiply(_engine.TensorMultiply(forget, hidden), _engine.ScalarMinusTensor(ops.One, update)),
            _engine.TensorMultiply(update, candidate));
    }

    /// <summary>XMem's <c>GroupResBlock</c>: two 3x3 convolutions on ReLU inputs plus the (projected) input.</summary>
    private sealed record ResBlock(ConvolutionalLayer<T> Conv1, ConvolutionalLayer<T> Conv2, ConvolutionalLayer<T>? Downsample)
    {
        public Tensor<T> Forward(DEVAPropagationNetwork<T> n, Tensor<T> g)
        {
            var r = Conv2.Forward(n._engine.ReLU(Conv1.Forward(n._engine.ReLU(g))));
            return n._engine.TensorAdd(r, Downsample is null ? g : Downsample.Forward(g));
        }
    }

    /// <summary>XMem's <c>FeatureFusionBlock</c>: the 1/16 image features joined to each object's features, a residual
    /// block, CBAM (channel then spatial attention) added back, and a second residual block.</summary>
    private sealed record FusionBlock(ResBlock Block1, DenseLayer<T> Gate1, DenseLayer<T> Gate2,
        ConvolutionalLayer<T> Spatial, LayerBase<T> SpatialNorm, ResBlock Block2)
    {
        public Tensor<T> Forward(DEVAPropagationNetwork<T> n, Tensor<T> x, Tensor<T> g)
        {
            var e = n._engine;
            int o = g.Shape[0];
            g = Block1.Forward(n, e.TensorConcatenate(new[] { n.PerObject(x, o), g }, 1));
            int c = g.Shape[1];
            var channel = e.TensorAdd(Gate2.Forward(Gate1.Forward(e.ReduceMean(g, new[] { 2, 3 }, false))),
                Gate2.Forward(Gate1.Forward(e.ReduceMax(g, new[] { 2, 3 }, false))));                       // [O, C]
            var r = e.TensorMultiply(g, e.TensorBroadcastTo(e.Reshape(e.Sigmoid(channel), new[] { o, c, 1, 1 }), g.Shape.ToArray()));
            var pooled = e.TensorConcatenate(new[] { e.ReduceMax(r, new[] { 1 }, true), e.ReduceMean(r, new[] { 1 }, true) }, 1);
            var spatial = e.Sigmoid(SpatialNorm.Forward(Spatial.Forward(pooled)));
            r = e.TensorMultiply(r, e.TensorBroadcastTo(spatial, r.Shape.ToArray()));
            return Block2.Forward(n, e.TensorAdd(g, r));
        }
    }
}
