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
/// Mask DINO: Towards A Unified Transformer-based Framework for Object Detection and Segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Mask DINO extends the powerful DINO object detector with a mask prediction
/// branch, creating a unified architecture that handles object detection, instance segmentation,
/// panoptic segmentation, and semantic segmentation all in one model. Instead of building separate
/// models for each task, Mask DINO uses a shared backbone and query-based transformer to do everything.
///
/// Common use cases:
/// - Joint object detection + instance segmentation
/// - Panoptic segmentation (detecting all things and stuff)
/// - Research requiring a unified detection-segmentation framework
/// - Production systems needing both detection boxes and segmentation masks
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Built on DINO detector with deformable attention transformer encoder-decoder
/// - Adds a mask branch using dot product between query embeddings and pixel embeddings
/// - Unified query matching for both box and mask predictions via Hungarian matching
/// - Backbone: ResNet-50 or Swin-L
/// - Achieves 54.5 AP on COCO instance, 59.4 PQ on COCO panoptic
/// </para>
/// <para>
/// <b>Reference:</b> Li et al., "Mask DINO: Towards A Unified Transformer-based Framework
/// for Object Detection and Segmentation", CVPR 2023.
/// </para>
/// <para>
/// <b>Implementation status:</b> the native layers are Mask DINO's architecture (IDEA-Research/MaskDINO, R50 panoptic
/// config): a ResNet-50 (or Swin-L) backbone; the MaskDINOEncoder, a 6-layer multi-scale deformable encoder (2048-wide
/// FFNs) over res3-res5 and one extra stride-64 level, with a one-level FPN to the stride-4 mask features; and the
/// MaskDINODecoder, which selects 300 queries from the encoder's top proposals and refines them and their boxes through
/// 9 deformable decoder layers (their reference boxes initialized from the selected encoder masks, mask2box), predicting
/// sigmoid class scores, dot-product masks and (look-forward-twice) boxes after
/// each. Training without a custom loss runs the paper's criterion: Hungarian matching and focal class, mask BCE and
/// Dice, box L1 and GIoU losses on the encoder proposals, the initial queries and every layer, plus the mask denoising
/// branch (100 noised label/box queries per step from the label embedding, supervised without matching). The mask
/// terms read 12544 points (uniform for the matcher, importance-sampled for the loss), drawn from the seeded generator.
/// </para>
/// <para>Native checkpoints must include the registered deformable encoder and decoder weights.
/// Compatible layouts load in place. Use the original release to open older checkpoints whose
/// weights cannot be mapped to this graph. Loading such a checkpoint throws <see cref="System.IO.InvalidDataException"/>.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a MaskDINO model for joint detection and segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 80);
/// var model = new MaskDINO&lt;double&gt;(architecture, options: new MaskDINOOptions { NumClasses = 80 });
///
/// // Or load a pre-trained ONNX model for unified detection-segmentation
/// var onnxModel = new MaskDINO&lt;double&gt;(architecture, "maskdino.onnx", options: new MaskDINOOptions { NumClasses = 80 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Mask DINO: Towards A Unified Transformer-based Framework for Object Detection and Segmentation", "https://arxiv.org/abs/2206.02777", Year = 2023, Authors = "Feng Li, Hao Zhang, Huaizhe Xu, Shilong Liu, Lei Zhang, Lionel M. Ni, Heung-Yeung Shum")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 0.0001, WeightDecay = 0.05, MaxGradientNorm = 0.01,
                Schedule = AiDotNet.LearningRateSchedulers.LearningRateSchedulerType.MultiStep, DecayRate = 0.1,
                MilestoneFractions = [0.8889, 0.9630],
                Source = "Li et al. 2023, Sec. 4 (configs/coco/instance-segmentation/Base-COCO-InstanceSegmentation.yaml SOLVER): AdamW with an initial learning rate of 0.0001 and weight decay 0.05, BACKBONE_MULTIPLIER 0.1, full-model gradient clipping at 0.01, and the rate decayed by detectron2's default GAMMA 0.1 at STEPS (327778, 355092) of MAX_ITER 368750.")]
public partial class MaskDINO<T> : Common.PanopticSegmentationBase<T>, AiDotNet.Interfaces.ITrainingObjectiveProvider<T>
{
    private readonly MaskDINOOptions _options;

    #region Fields

    // Only Mask DINO's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from PanopticSegmentationBase -> SegmentationModelBase.
    private readonly int _numQueries;
    private readonly MaskDINOModelSize _modelSize;
    // The paper's backbone, deformable pixel decoder and query decoder, held in Layers in that order.
    private readonly Common.MaskDinoNetworkConfiguration _configuration;
    private Common.MaskDinoNetwork<T>? _network;
    private protected override bool RequiresComponentCheckpoint => _network is not null;

    // Draws the set-prediction loss's sampled points. The network shares this instance; as the model's own field it is part
    // of the model's state, so a clone or a restored checkpoint continues the stream.
    private Random? _trainingRandom;
    private bool _lazyShapesResolved;
    // The caller's loss function, null when none was given (then the set-prediction loss trains). A clone replays the
    // constructor with this, not with the base's resolved LossFunction, so it trains the same objective.
    private ILossFunction<T>? _lossFunction;
    private bool _usesSetPredictionLoss => _lossFunction is null;

    #endregion

    #region Properties

    // SupportsTraining, NumClasses, InputHeight, InputWidth and IsOnnxMode are inherited from
    // SegmentationModelBase and say exactly the same thing.
    internal bool UseNativeMode => _useNativeMode;
    internal MaskDINOModelSize ModelSize => _modelSize;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes Mask DINO in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW as specified in the paper).</param>
    /// <param name="lossFunction">Loss function (default: CrossEntropyLoss).</param>
    /// <param name="numClasses">Number of output classes (default: 80 for COCO).</param>
    /// <param name="numQueries">Number of object queries (default: 300, as in the paper).</param>
    /// <param name="modelSize">Backbone size (default: R50).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable Mask DINO model. 300 queries means the model
    /// can detect and segment up to 300 objects per image. The unified architecture jointly
    /// optimizes both detection boxes and segmentation masks.
    /// </para>
    /// </remarks>
    public MaskDINO(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        MaskDINOOptions? options = null)
        : this(options ?? new MaskDINOOptions(), architecture, optimizer, lossFunction)
    {
    }

    private MaskDINO(
        MaskDINOOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction)

        // The base resolves options.NumClasses/native-mode/optimizer. `optimizer` is passed straight through,
        // INCLUDING null: the base defaults it lazily via CreateDefaultOptimizer(), which is the one
        // thing `optimizer ?? new AdamWOptimizer<...>(this)` could never do in a constructor initializer.
        : base(architecture, optimizer, Common.IgnoreIndexCrossEntropyLoss<T>.Resolve(lossFunction, options.IgnoreIndex, options.NumClasses), options.NumClasses,
               Math.Max(1, options.NumClasses / 3), options.NumClasses - Math.Max(1, options.NumClasses / 3))
    {
        options.Validate();
        _options = options;
        Options = _options;
        // The network clips at the solver's full-model norm, so the step has one bound and not min(MaxGradNorm, 1).
        MaxGradNorm = NumOps.FromDouble(options.MaxGradNorm);
        // Mask DINO's own detection-scale defaults, which differ from the base's 512x512.
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 800;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1333;
        _numQueries = options.NumQueries;
        _modelSize = options.ModelSize;

        _lossFunction = lossFunction;
        _configuration = CreateConfiguration(options, _height, _width, _channels);
        InitializeLayers();
    }

    /// <summary>
    /// Initializes Mask DINO in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="numClasses">Number of output classes (default: 80).</param>
    /// <param name="numQueries">Number of object queries (default: 300).</param>
    /// <param name="modelSize">Backbone size for metadata (default: R50).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained Mask DINO from ONNX for fast inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public MaskDINO(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        MaskDINOOptions? options = null)
        : this(options ?? new MaskDINOOptions(), architecture, onnxModelPath)
    {
    }

    private MaskDINO(
        MaskDINOOptions options,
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
    /// Runs a forward pass to produce detection boxes and segmentation masks.
    /// </summary>
    /// <param name="input">The input image tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>Per-pixel segmentation logits tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pass an image to get joint detection and segmentation predictions.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? Forward(input) : PredictOnnx(input);
    }

    #endregion

    #region Private Methods

    /// <summary>
    /// Mask DINO's network for <paramref name="options"/> (maskdino_R50_bs16_50ep_3s_dowsample1_2048.yaml): the R50 or
    /// Swin-L backbone, the MaskDINOEncoder (6 deformable layers with 2048-wide FFNs over res3-res5 and one extra
    /// stride-64 level, then the res2 FPN) and the MaskDINODecoder (300 queries selected from the encoder's proposals,
    /// 9 deformable decoder layers with a shared box head, sigmoid classes).
    /// </summary>
    internal static Common.MaskDinoNetworkConfiguration CreateConfiguration(MaskDINOOptions options, int height, int width, int channels = 3)
    {
        var backbone = options.ModelSize == MaskDINOModelSize.SwinLarge
            ? Common.MultiScaleBackboneConfiguration.Swin(192, new[] { 2, 2, 18, 2 }, new[] { 6, 12, 24, 48 }, 12, height, width, 0.3, channels)
            : Common.MultiScaleBackboneConfiguration.ResNet(new[] { 3, 4, 6, 3 }, channels);
        var configuration = options.ArchitectureOverride
            ?? Common.MaskDinoNetworkConfiguration.MaskDino(backbone, options.NumClasses, options.NumQueries);
        return configuration with { Classes = options.NumClasses, Dropout = options.DropRate };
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
            var predictions = _network.Forward(input, training: IsTrainingMode);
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
    /// Mask DINO's detectron2 solver (configs/coco/instance-segmentation/Base-COCO-InstanceSegmentation.yaml and
    /// maskdino/config.py): AdamW at 1e-4 with weight decay 0.05, the backbone at 0.1x, no decay on normalization and embedding
    /// parameters, and full-model gradient clipping at <c>MaxGradNorm</c> (0.01).
    /// </summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        if (_network is null) return base.CreateDefaultOptimizer();
        var solver = new Common.DetectronSolver(1e-4, 0.05, BackboneMultiplier: 0.1, ClipValue: _options.MaxGradNorm, NoNormDecay: true, NoEmbeddingDecay: true);
        return PaperOptimizerFactory.VerifyHandBuilt(this, solver.Create(CollectTrainableParameters(), _network.BackboneLayers,
            _network.EmbeddingLayers(), LayersIncludingComponents().Cast<object?>().Concat(_network.ParameterModules())));
    }

    /// <inheritdoc />
    /// <remarks>A loss configured after construction replaces the set-prediction objective, as the constructor's does.</remarks>
    private protected override void OnLossFunctionConfigured(ILossFunction<T> lossFunction) => _lossFunction = lossFunction;

    /// <inheritdoc />
    /// <remarks>The optimizer built on supplied layers clips at <c>MaxGradNorm</c> too, the network's norm.</remarks>
    private protected override double DefaultGradientClipNorm => _options.MaxGradNorm;

    /// <summary>
    /// Trains with Mask DINO's Hungarian set-prediction loss (focal class, mask and Dice, box L1 and GIoU over the encoder
    /// output, the initial queries and every decoder layer) when no loss function was given.
    /// </summary>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
    {
        if (!LearningRuleTakesStep(input, expected)) return false;
        if (!_useNativeMode) throw new NotSupportedException("Training is not supported in ONNX inference mode.");
        TrainWithCustomObjective(input, expected, SetPredictionLoss, Optimizer);
        return true;
    }

    private protected override bool LearningRuleTakesStep(Tensor<T> input, Tensor<T> target)
        => _usesSetPredictionLoss && _network is not null;

    private protected override bool SplitsDeclaredObjectiveOverBatch => _usesSetPredictionLoss && _network is not null;

    // The set-prediction loss divides by the segments of every process (detectron2's all-reduced num_masks).
    private protected override bool NormalizesObjectiveOverProcesses => _usesSetPredictionLoss && _network is not null;

    private protected override void JoinObjectiveNormalizersWithoutRows()
        => Common.MaskDinoSetLoss.JoinWithoutRows(_network ?? throw new InvalidOperationException("The native network is not initialized."),
            Common.MaskDinoLossWeights.MaskDino);

    // Under gradient accumulation each part's share of the whole batch's set-prediction loss (MaskDinoSetLoss.Shares).
    private protected override Func<Tensor<T>>? DeclaredMicroBatchObjective(Tensor<T> input, Tensor<T> target)
        => !LearningRuleTakesStep(input, target) ? null
            : AccumulatingBatch?.ObjectiveOf(input, SetPredictionShares) ?? (() => SetPredictionLoss(input, target));

    /// <summary>The set-prediction loss of one training batch, recomputed from the input.</summary>
    internal Tensor<T> SetPredictionLoss(Tensor<T> input, Tensor<T> expected) => SetPredictionShares(new[] { (input, expected) })(0);

    // The set-prediction loss of a batch given in parts, as each part's share: normalized over every part, with each
    // image's draws from its own generator, so the shares sum to the loss of the batch in one part.
    private Func<int, Tensor<T>> SetPredictionShares(IReadOnlyList<(Tensor<T> Input, Tensor<T> Target)> parts)
    {
        var network = _network ?? throw new InvalidOperationException("The native network is not initialized.");
        return Common.MaskDinoSetLoss.Shares(network, parts.Select(part => Common.MaskDinoSetLoss.Batched(part)).ToList(), _options.NumClasses,
            _options.IgnoreIndex, Common.MaskDinoLossWeights.MaskDino, _ => null, _ => null, () => IsTrainingMode, () => BeginObjectiveEvaluation());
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
        using var evaluation = BeginObjectiveEvaluation();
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
        // Supplied layers were measured at the model's size, which decides the map each stride reads.
        bool resnet = _configuration.Pixel.Backbone.Kind == Common.MultiScaleBackboneKind.ResNet
            && Architecture.Layers is not { Count: > 0 };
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
        if (_onnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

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
    /// Initializes the encoder and decoder layers for Mask DINO.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In native mode, builds the backbone encoder (ResNet/Swin), deformable
    /// transformer encoder-decoder, and mask prediction head. In ONNX mode, layers are skipped.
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
        _network = new Common.MaskDinoNetwork<T>(Engine, layers, _configuration,
            _trainingRandom = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42), suppliedBackbone: supplied);
        Layers.AddRange(layers);
        _encoderLayerEnd = Layers.Count;
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Collects metadata describing this Mask DINO model's configuration.
    /// </summary>
    /// <returns>Model metadata including type, architecture, and serialized data.</returns>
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
                { "ModelName", "MaskDINO" }, { "InputHeight", _height }, { "InputWidth", _width },
                { "InputChannels", _channels }, { "NumClasses", _numClasses },
                { "NumQueries", _numQueries }, { "ModelSize", _modelSize.ToString() },
                { "DecoderDim", _configuration.Dim }, { "UseNativeMode", _useNativeMode },
                { "NumLayers", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    // Dispose is inherited: SegmentationModelBase already disposes _onnxSession and sets _disposed,
    // and Mask DINO owns no further unmanaged resources.

    #endregion

    #region IPanopticSegmentation Implementation

    // NumClasses, InputHeight, InputWidth, IsOnnxMode, Segment, NumStuffClasses and NumThingClasses
    // are all supplied by SegmentationModelBase / PanopticSegmentationBase.

    /// <inheritdoc/>
    public override PanopticSegmentationResult<T> SegmentPanoptic(Tensor<T> image)
        => SegmentPanopticFromSemanticPrediction(image);

    #endregion
}
