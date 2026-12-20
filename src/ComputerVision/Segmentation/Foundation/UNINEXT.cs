using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// UNINEXT: Universal Instance Perception as Object Discovery and Retrieval.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> UNINEXT reformulates over 10 different instance perception tasks into a
/// unified "discover and retrieve" framework. Whether you need object detection, instance segmentation,
/// single-object tracking, multi-object tracking, video instance segmentation, or referring expression
/// segmentation, UNINEXT handles them all with one model by using task-specific prompt embeddings.
///
/// Common use cases:
/// - Multi-task instance perception (detection + segmentation + tracking)
/// - Video object segmentation with tracking
/// - Referring expression comprehension (find object from text description)
/// - SOTA results on 20+ benchmarks simultaneously
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Unified query representation for all instance perception tasks
/// - Task-specific prompt embeddings select which task to perform
/// - Backbone: ResNet-50, Swin-L, or ViT-H
/// - Deformable transformer encoder-decoder
/// - SOTA on 20+ benchmarks across detection, segmentation, tracking
/// </para>
/// <para>
/// <b>Reference:</b> Yan et al., "Universal Instance Perception as Object Discovery and Retrieval",
/// CVPR 2023.
/// </para>
/// <para>
/// <b>Implementation status:</b> the native layers are UNINEXT's visual architecture (MasterBin-IIAU/UNINEXT, R50
/// image-level config): a ResNet-50 (or Swin-L) backbone, a 6-layer multi-scale deformable encoder over four levels
/// with a stride-4 FPN, and a Deformable DETR / DINO-style decoder that selects 900 queries from the encoder's top
/// proposals and refines them through 6 deformable layers with per-layer box-refinement heads. Differences from the
/// paper, which this library cannot provide: there is no BERT prompt encoder or early visual-language fusion, so
/// objects are retrieved with a linear class head instead of prompt-embedding similarity, and masks are the dot product
/// of a mask embedding with the stride-4 features rather than UNINEXT's CondInst dynamic-convolution mask head. The
/// ViT-H variant is not supported.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a UNINEXT model for unified instance perception (detection + segmentation + tracking)
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 80);
/// var model = new UNINEXT&lt;double&gt;(architecture, options: new UNINEXTOptions { NumClasses = 80 });
///
/// // Or load a pre-trained ONNX model for multi-task instance perception
/// var onnxModel = new UNINEXT&lt;double&gt;(architecture, "uninext.onnx", options: new UNINEXTOptions { NumClasses = 80 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelTask(ModelTask.Detection)]
[ModelTask(ModelTask.Tracking)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Universal Instance Perception as Object Discovery and Retrieval", "https://arxiv.org/abs/2303.06674", Year = 2023, Authors = "Yan et al.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 0.0002, WeightDecay = 0.05, MaxGradientNorm = 0.1,
                Schedule = LearningRateSchedulerType.MultiStep, DecayRate = 0.1, MilestoneFractions = [0.8333],
                Source = "Yan et al. 2023, projects/UNINEXT/configs/image_joint_r50.yaml SOLVER: AdamW with BASE_LR 0.0002 and weight decay 0.05, BACKBONE_MULTIPLIER 0.1, LINEAR_PROJ_MULTIPLIER 0.1 (uninext/config.py), full-model gradient clipping at 0.1, and the rate decayed by detectron2's default GAMMA 0.1 at STEPS (76658,) of MAX_ITER 91990.")]
public partial class UNINEXT<T> : Common.PanopticSegmentationBase<T>, AiDotNet.Interfaces.ITrainingObjectiveProvider<T>
{
    private readonly UNINEXTOptions _options;

    #region Fields

    // Only UNINEXT's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from PanopticSegmentationBase -> SegmentationModelBase.
    private readonly int _numQueries;
    private readonly UNINEXTModelSize _modelSize;
    // The paper's backbone, deformable pixel decoder and query decoder, held in Layers in that order.
    private readonly Common.MaskDinoNetworkConfiguration _configuration;
    private Common.MaskDinoNetwork<T>? _network;
    private bool _lazyShapesResolved;
    // The caller's loss function, null when none was given (then the set-prediction loss trains). A clone replays the
    // constructor with this, not with the base's resolved LossFunction, so it trains the same objective.
    private readonly ILossFunction<T>? _lossFunction;
    private bool _usesSetPredictionLoss => _lossFunction is null;

    #endregion

    #region Properties

    // SupportsTraining, NumClasses, InputHeight, InputWidth and IsOnnxMode are inherited from
    // SegmentationModelBase and say exactly the same thing.
    internal bool UseNativeMode => _useNativeMode;
    internal UNINEXTModelSize ModelSize => _modelSize;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes UNINEXT in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW as in the paper).</param>
    /// <param name="lossFunction">Loss function (default: CrossEntropyLoss).</param>
    /// <param name="numClasses">Number of output classes (default: 80 for COCO).</param>
    /// <param name="numQueries">Number of object queries (default: 300).</param>
    /// <param name="modelSize">Backbone size (default: R50).</param>
    /// <param name="dropRate">Dropout rate (default: 0.1).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable UNINEXT model. Task-specific prompts are embedded
    /// with the queries so the model knows which of 10+ tasks to perform during inference.
    /// </para>
    /// </remarks>
    public UNINEXT(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        UNINEXTOptions? options = null)
        : this(options ?? new UNINEXTOptions(), architecture, optimizer, lossFunction)
    {
    }

    private UNINEXT(
        UNINEXTOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction)

        // The base resolves options.NumClasses/native-mode, and defaults `optimizer` LAZILY via
        // CreateDefaultOptimizer() - which is why null is passed straight through instead of
        // `optimizer ?? new AdamWOptimizer<...>(this)`, an expression that cannot appear in a
        // constructor initializer.
        : base(architecture, optimizer, Common.IgnoreIndexCrossEntropyLoss<T>.Resolve(lossFunction, options.IgnoreIndex, options.NumClasses), options.NumClasses,
               Math.Max(1, options.NumClasses / 3), options.NumClasses - Math.Max(1, options.NumClasses / 3))
    {
        options.Validate();
        _options = options;
        Options = _options;
        // UNINEXT's own detection-scale defaults, which differ from the base's 512x512.
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 800;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1333;
        _numQueries = options.NumQueries;
        _modelSize = options.ModelSize;

        _lossFunction = lossFunction;
        _configuration = CreateConfiguration(options, _height, _width, _channels);
        InitializeLayers();
    }

    /// <summary>
    /// Initializes UNINEXT in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="numClasses">Number of output classes (default: 80).</param>
    /// <param name="numQueries">Number of object queries (default: 300).</param>
    /// <param name="modelSize">Backbone size for metadata (default: R50).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained UNINEXT from ONNX for fast multi-task inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public UNINEXT(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        UNINEXTOptions? options = null)
        : this(options ?? new UNINEXTOptions(), architecture, onnxModelPath)
    {
    }

    private UNINEXT(
        UNINEXTOptions options,
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath)

        // The base's ONNX constructor already validates the path, sets ONNX mode, resolves the input
        // geometry and opens the InferenceSession - the same twenty lines this used to repeat.
        : base(architecture, onnxModelPath, options.NumClasses,
               Math.Max(1, options.NumClasses / 3), options.NumClasses - Math.Max(1, options.NumClasses / 3))
    {
        options.Validate();
        _options = options;
        Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 800;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1333;
        _numQueries = options.NumQueries;
        _modelSize = options.ModelSize;

        _configuration = CreateConfiguration(options, _height, _width, _channels);

        InitializeLayers();
    }

    #endregion

    #region Public Methods

    /// <summary>
    /// Runs a forward pass through UNINEXT for unified instance perception.
    /// </summary>
    /// <param name="input">The input image tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>Per-pixel segmentation logits tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pass an image to get unified instance perception predictions.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? Forward(input) : PredictOnnx(input);
    }

    #endregion

    #region Private Methods

    /// <summary>
    /// UNINEXT's visual network for <paramref name="options"/> (Yan et al. 2023, Sec. 4.1, Deformable DETR / DINO
    /// settings): the R50 or Swin-L backbone, the 6-layer deformable encoder over four levels and a decoder of 900
    /// queries selected from the encoder's proposals, 6 deformable layers with per-layer box refinement heads.
    /// </summary>
    internal static Common.MaskDinoNetworkConfiguration CreateConfiguration(UNINEXTOptions options, int height, int width, int channels = 3)
    {
        var backbone = options.ModelSize == UNINEXTModelSize.SwinLarge
            ? Common.MultiScaleBackboneConfiguration.Swin(192, new[] { 2, 2, 18, 2 }, new[] { 6, 12, 24, 48 }, 12, height, width, 0.3, channels)
            : Common.MultiScaleBackboneConfiguration.ResNet(new[] { 3, 4, 6, 3 }, channels);
        var configuration = options.ArchitectureOverride
            ?? Common.MaskDinoNetworkConfiguration.MaskDino(backbone, options.NumClasses, options.NumQueries, decoderLayers: 6, perLayerBoxHeads: true,
                denoisingQueries: 0, lookForwardTwice: false, maskBoxInitialization: false);
        return configuration with { Classes = options.NumClasses };
    }

    /// <inheritdoc />
    /// <remarks>
    /// Backbone, pixel decoder and query decoder, then MaskFormer semantic inference on the last decoder layer's
    /// prediction: per-class log scores <c>[B, K, H, W]</c> at the input size. Layers supplied through
    /// <c>Architecture.Layers</c> run as a sequential chain instead.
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
            output = Common.MaskDinoNetwork<T>.SemanticInference(Engine, predictions[predictions.Count - 1], input.Shape[2], input.Shape[3]);
        }

        if (!hasBatch) output = RemoveBatchDimension(output);
        return output;
    }

    /// <summary>
    /// The training forward: the same semantic scores <see cref="Forward"/> returns (the network is not a sequential
    /// chain, so the base layer walk would train a different tensor). The layer seeds are wired first, as the base does.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        EnsureLayerRandomSeedsWired();
        return Forward(input);
    }

    /// <summary>
    /// UNINEXT's solver (projects/UNINEXT/configs/image_joint_r50.yaml, uninext/config.py and train_net.py build_optimizer):
    /// AdamW at 2e-4 with weight decay 0.05 on every parameter, the backbone and the deformable sampling offsets at 0.1x,
    /// and full-model gradient clipping at 0.1.
    /// </summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        if (_network is null) return base.CreateDefaultOptimizer();
        var solver = new Common.DetectronSolver(2e-4, 0.05, BackboneMultiplier: 0.1, ClipValue: 0.1, NoNormDecay: false, NoEmbeddingDecay: false, SamplingOffsetMultiplier: 0.1);
        return PaperOptimizerFactory.VerifyHandBuilt(this, solver.Create(CollectTrainableParameters(), _network.BackboneLayers,
            Enumerable.Empty<ILayer<T>>(), LayersIncludingComponents().Cast<object?>().Concat(_network.ParameterModules())));
    }

    /// <summary>
    /// Trains with UNINEXT's Hungarian set-prediction loss (focal class, mask and Dice, box L1 and GIoU over the encoder
    /// output, the initial queries and every decoder layer) when no loss function was given.
    /// </summary>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
    {
        if (!_usesSetPredictionLoss || _network is null) return false;
        if (!_useNativeMode) throw new NotSupportedException("Training is not supported in ONNX inference mode.");
        TrainWithCustomObjective(input, expected, SetPredictionLoss, Optimizer);
        return true;
    }

    /// <summary>The set-prediction loss of one training batch, recomputed from the input.</summary>
    internal Tensor<T> SetPredictionLoss(Tensor<T> input, Tensor<T> expected)
    {
        var network = _network ?? throw new InvalidOperationException("The native network is not initialized.");
        bool hasBatch = input.Rank == 4;
        var batched = hasBatch ? input : AddBatchDimension(input);
        var target = hasBatch ? expected : Engine.Reshape(expected, new[] { 1 }.Concat(expected.Shape.ToArray()).ToArray());
        return Common.MaskDinoSetLoss.Loss(network.Forward(batched, encoderOutput: true), target, _options.NumClasses, _options.IgnoreIndex,
            Common.MaskDinoLossWeights.Uninext);
    }

    /// <inheritdoc/>
    TrainingObjectiveKind AiDotNet.Interfaces.ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    /// <inheritdoc/>
    Tensor<T> AiDotNet.Interfaces.ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <summary>The objective a training step minimizes: the set-prediction loss, or the configured loss when one was given.</summary>
    T AiDotNet.Interfaces.ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        if (!_usesSetPredictionLoss || _network is null || !_useNativeMode) return EvaluateTrainingObjective(input, target);
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return SetPredictionLoss(input, target).ToArray()[0];
    }

    /// <summary>
    /// Resolves the lazy layers through one real forward: the network is not a sequential layer chain. A ResNet backbone
    /// sizes every weight by channel count, so it is probed at 64x64; a Swin backbone's token grid is fixed at construction.
    /// </summary>
    protected override void ResolveLazyLayerShapes()
    {
        if (_lazyShapesResolved) return;
        if (_network is null) { base.ResolveLazyLayerShapes(); return; }
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        bool resnet = _configuration.Pixel.Backbone.Kind == Common.MultiScaleBackboneKind.ResNet;
        int probeHeight = resnet ? Math.Min(_height, 64) : _height, probeWidth = resnet ? Math.Min(_width, 64) : _width;
        using (InferenceMode.Enter())
        {
            _network.Forward(new Tensor<T>(new[] { 1, _channels, probeHeight, probeWidth }));
        }

        _lazyShapesResolved = true;
    }

    /// <summary>Registers the deformable encoder and decoder layers, which are parameter modules rather than layers.</summary>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent("maskdino-deformable-layers", new DelegatingCvParameterModule<T>(DeformableModules));
    }

    private IEnumerable<AiDotNet.Interfaces.IParameterSource<T>?> DeformableModules()
        => _network is null ? Enumerable.Empty<AiDotNet.Interfaces.IParameterSource<T>?>() : _network.ParameterModules();

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var onnxInput = CvTensorOps<T>.ToOnnxFloat(input);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "pixel_values";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) };
        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();
        var result = CvTensorOps<T>.FromOnnxFloat(outputTensor);
        if (!hasBatch) result = RemoveBatchDimension(result);
        return result;
    }

    // AddBatchDimension and RemoveBatchDimension come from SegmentationModelBase.

    #endregion

    #region Abstract Implementation

    /// <summary>
    /// Initializes the encoder and decoder layers for UNINEXT.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In native mode, builds the backbone encoder and query-based decoder.
    /// In ONNX mode, no layers are created.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (_configuration is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
        {
            if (Layers.Count == 0) Layers.AddRange(Architecture.Layers);
            _encoderLayerEnd = Architecture.Layers.Count;
            return;
        }

        if (_options.ModelSize == UNINEXTModelSize.ViTHuge && _options.ArchitectureOverride is null)
            throw new NotSupportedException(
                "UNINEXT's ViT-H backbone (a ViTDet simple feature pyramid over a plain ViT) is not available in this library; " +
                "use R50 or SwinLarge, supply the backbone through Architecture.Layers, or load an ONNX model.");
        var layers = new List<LayerBase<T>>();
        _network = new Common.MaskDinoNetwork<T>(Engine, layers, _configuration,
            AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.Count;
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Collects metadata describing this UNINEXT model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns a summary for saving or display.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "UNINEXT" }, { "InputHeight", _height }, { "InputWidth", _width },
                { "InputChannels", _channels }, { "NumClasses", _numClasses },
                { "NumQueries", _numQueries }, { "ModelSize", _modelSize.ToString() },
                { "DecoderDim", _configuration.Dim }, { "UseNativeMode", _useNativeMode },
                { "NumLayers", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    // Dispose is inherited: SegmentationModelBase already disposes _onnxSession and sets _disposed,
    // and UNINEXT owns no further unmanaged resources.

    #endregion

    #region IPanopticSegmentation Implementation

    // NumClasses, InputHeight, InputWidth, IsOnnxMode, Segment, NumStuffClasses and NumThingClasses
    // are all supplied by SegmentationModelBase / PanopticSegmentationBase.

    /// <inheritdoc/>
    public override PanopticSegmentationResult<T> SegmentPanoptic(Tensor<T> image)
        => SegmentPanopticFromSemanticPrediction(image);

    #endregion
}
