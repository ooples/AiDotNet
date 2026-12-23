using AiDotNet.Interfaces;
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
/// Mask2Former: Masked-attention Mask Transformer for Universal Image Segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Mask2Former is a universal segmentation model that handles semantic,
/// instance, and panoptic segmentation with a single unified architecture. Instead of designing
/// separate models for each task, Mask2Former uses a transformer decoder with "masked cross-attention"
/// that restricts each query to attend only to its predicted mask region. This makes it highly
/// efficient and accurate across all segmentation tasks.
///
/// Common use cases:
/// - Panoptic segmentation (stuff + things in one pass, e.g., road + cars + people)
/// - Instance segmentation (individual object masks, e.g., "car 1", "car 2")
/// - Semantic segmentation (per-pixel class labels, e.g., "road", "sky", "building")
/// - Multi-task deployment where one model serves all segmentation needs
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Backbone: Swin Transformer or ResNet producing multi-scale features
/// - Pixel Decoder: Multi-Scale Deformable Attention Transformer (MSDeformAttn)
/// - Transformer Decoder: 9 layers with masked cross-attention (restricts attention to predicted masks)
/// - 100 learnable object queries predict class labels and binary masks
/// - Achieves 57.8 PQ on COCO panoptic, 83.3 AP on Cityscapes instance
/// </para>
/// <para>
/// <b>Reference:</b> Cheng et al., "Masked-attention Mask Transformer for Universal Image
/// Segmentation", CVPR 2022.
/// </para>
/// <para>
/// <b>Architecture:</b> the native model builds the paper's network (the official facebookresearch/Mask2Former
/// defaults): the backbone (Swin-T/S/B/L as <c>D2SwinTransformer</c> with per-stage output LayerNorms, or a bottleneck
/// R50/R101), the <c>MSDeformAttnPixelDecoder</c> (6 deformable encoder layers over res3..res5, d=256, FFN 1024, 8 heads,
/// 4 points; FPN to the 1/4 mask features) and the <c>MultiScaleMaskedTransformerDecoder</c> (9 layers, 100 queries,
/// hidden 256, FFN 2048, masked cross-attention cycling 1/32, 1/16, 1/8), with a linear <c>K + 1</c> class head and a
/// 3-layer mask MLP. Its output is Mask2Former's <c>semantic_inference</c> at the input resolution, and it trains with
/// the paper's set-prediction loss (Hungarian matching, class CE with no-object weight 0.1, mask BCE and Dice, deep
/// supervision on every decoder layer) unless a loss function is supplied. Layers supplied through
/// <c>Architecture.Layers</c>, or an ONNX model, run in its place.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Mask2Former model for universal image segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 150);
/// var model = new Mask2Former&lt;double&gt;(architecture, options: new Mask2FormerOptions { NumClasses = 150 });
///
/// // Or load a pre-trained ONNX model for panoptic segmentation
/// var onnxModel = new Mask2Former&lt;double&gt;(architecture, "mask2former.onnx", options: new Mask2FormerOptions { NumClasses = 150 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Masked-attention Mask Transformer for Universal Image Segmentation", "https://arxiv.org/abs/2112.01527", Year = 2022, Authors = "Bowen Cheng, Ishan Misra, Alexander G. Schwing, Alexander Kirillov, Rohit Girdhar")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 0.0001, WeightDecay = 0.05, MaxGradientNorm = 0.01,
                Schedule = LearningRateSchedulerType.MultiStep, DecayRate = 0.1,
                MilestoneFractions = [0.88889, 0.96296],
                Source = "Cheng et al. 2022, Sec. 4 and configs/coco/panoptic-segmentation/Base-COCO-PanopticSegmentation.yaml SOLVER: AdamW with BASE_LR 0.0001 and WEIGHT_DECAY 0.05, the rate decayed by 10x at STEPS (327778, 355092) of MAX_ITER 368750, full-model gradient clipping at CLIP_VALUE 0.01, BACKBONE_MULTIPLIER 0.1 and no decay on norm and embedding parameters (the last two built by the model's DetectronSolver). WARMUP_FACTOR 1.0 makes the 10 warmup iterations a no-op, so none is declared.")]
public partial class Mask2Former<T> : Common.PanopticSegmentationBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly Mask2FormerOptions _options;

    // Only Mask2Former's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from PanopticSegmentationBase -> SegmentationModelBase.
    // The caller's loss argument, kept verbatim (including null) so the clone plan replays null rather than
    // NeuralNetworkBase.LossFunction's resolved default: a clone then still trains the set-prediction loss.
    private ILossFunction<T>? _lossFunction;
    private Common.Mask2FormerNetwork<T>? _network;

    // Draws the set-prediction loss's sampled points. The network shares this instance; as the model's own field it is part
    // of the model's state, so a clone or a restored checkpoint continues the stream.
    private Random? _trainingRandom;
    private bool _lazyShapesResolved;

    /// <summary>
    /// Gets whether using native mode (trainable) or ONNX mode (inference only).
    /// </summary>
    internal bool UseNativeMode => _useNativeMode;
    internal Mask2FormerModelSize ModelSize => _options.ModelSize;

    /// <summary>The native network (backbone, pixel decoder, transformer decoder), or null for custom layers or ONNX.</summary>
    internal Common.Mask2FormerNetwork<T>? Network => _network;

    /// <summary>
    /// Mask2Former's stuff/thing split: the first third of the class list is "stuff" (amorphous
    /// regions like sky or road), the rest are countable "things". Kept as a static helper so both
    /// constructors can hand the same split to the panoptic base before any field is assigned.
    /// </summary>
    private static int StuffClassCount(int numClasses) => Math.Max(1, numClasses / 3);

    /// <summary>
    /// Initializes Mask2Former in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW with weight decay 0.05,
    /// as specified in the Mask2Former paper for all experiments).</param>
    /// <param name="lossFunction">Loss function. When omitted the model trains with the paper's set-prediction loss
    /// (Hungarian matching; class cross-entropy plus mask binary cross-entropy and Dice).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable Mask2Former model. The "queries" are learned
    /// representations that each predict one segment (object or stuff region). 100 queries means
    /// the model can predict up to 100 segments per image. The masked cross-attention mechanism
    /// makes training efficient by focusing each query on its relevant image region only.
    /// </para>
    /// </remarks>
    public Mask2Former(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        Mask2FormerOptions? options = null)
        : this(options ?? new Mask2FormerOptions(), architecture, optimizer, lossFunction)
    {
    }

    private Mask2Former(
        Mask2FormerOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction)

        : base(architecture, optimizer, Common.IgnoreIndexCrossEntropyLoss<T>.Resolve(lossFunction, options.IgnoreIndex, options.NumClasses), options.NumClasses,
               StuffClassCount(options.NumClasses), options.NumClasses - StuffClassCount(options.NumClasses))
    {
        options.Validate();
        _options = options;
        Options = _options;
        _lossFunction = lossFunction;
        InitializeLayers();
    }

    /// <summary>
    /// Builds the optimizer used when the constructor was given none.
    /// </summary>
    /// <returns>detectron2's AdamW solver configured from this model's options.</returns>
    /// <remarks>
    /// <para>
    /// The official solver (configs/coco/panoptic-segmentation/Base-COCO-PanopticSegmentation.yaml SOLVER and
    /// train_net.py build_optimizer): AdamW at 1e-4 with weight decay 0.05, the backbone at 0.1x (BACKBONE_MULTIPLIER), no
    /// decay on normalization parameters and <c>nn.Embedding</c> tables (WEIGHT_DECAY_NORM / WEIGHT_DECAY_EMBED 0), and
    /// full-model gradient-norm clipping at 0.01. Mask2Former's loss uses HUNGARIAN MATCHING, a discrete assignment, so a small parameter change can flip
    /// which prediction is matched to which target and produce an abrupt gradient; clipping bounds what one such flip
    /// can do.
    /// </para>
    /// </remarks>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        if (_options.LearningRate <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(_options.LearningRate), "Learning rate must be positive.");
        if (_options.WeightDecay < 0.0)
            throw new ArgumentOutOfRangeException(nameof(_options.WeightDecay), "Weight decay cannot be negative.");
        if (_options.MaxGradientNorm < 0.0)
            throw new ArgumentOutOfRangeException(nameof(_options.MaxGradientNorm), "Maximum gradient norm cannot be negative.");

        if (_network is not null)
        {
            var solver = new Common.DetectronSolver(_options.LearningRate, _options.WeightDecay, BackboneMultiplier: 0.1,
                ClipValue: _options.MaxGradientNorm, NoNormDecay: true, NoEmbeddingDecay: true);
            return PaperOptimizerFactory.VerifyHandBuilt(this,
                _network.CreateSolver(solver, CollectShapedTrainableParameters(), Layers, LayersIncludingComponents()));
        }

        return PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    WeightDecay = _options.WeightDecay,
                    EnableGradientClipping = _options.MaxGradientNorm > 0.0,
                    MaxGradientNorm = _options.MaxGradientNorm,
                }));
    }

    /// <summary>
    /// Initializes Mask2Former in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained Mask2Former for fast universal segmentation inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if file not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if ONNX load fails.</exception>
    public Mask2Former(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        Mask2FormerOptions? options = null)
        : this(options ?? new Mask2FormerOptions(), architecture, onnxModelPath)
    {
    }

    private Mask2Former(
        Mask2FormerOptions options,
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath)

        : base(architecture, onnxModelPath, options.NumClasses,
               StuffClassCount(options.NumClasses), options.NumClasses - StuffClassCount(options.NumClasses))
    {
        options.Validate();
        _options = options;
        Options = _options;
        InitializeLayers();
    }

    /// <summary>
    /// The network configuration of a model size: the official configs' backbone (Swin-T/S with window 7, Swin-B/L with
    /// the 384-pretrained window 12, drop path <see cref="SegmentationModelOptions.DropRate"/>; R50/R101) and the shared
    /// pixel-decoder / transformer-decoder defaults.
    /// </summary>
    internal static Common.Mask2FormerNetworkConfiguration PaperConfiguration(Mask2FormerModelSize size, int classes, int queries,
        int height, int width, int channels = 3, double dropPath = 0.3)
    {
        var backbone = size switch
        {
            Mask2FormerModelSize.R50 => Common.MultiScaleBackboneConfiguration.ResNet(new[] { 3, 4, 6, 3 }, channels),
            Mask2FormerModelSize.R101 => Common.MultiScaleBackboneConfiguration.ResNet(new[] { 3, 4, 23, 3 }, channels),
            Mask2FormerModelSize.SwinSmall => Common.MultiScaleBackboneConfiguration.Swin(96, new[] { 2, 2, 18, 2 }, new[] { 3, 6, 12, 24 }, 7, height, width, dropPath, channels),
            Mask2FormerModelSize.SwinBase => Common.MultiScaleBackboneConfiguration.Swin(128, new[] { 2, 2, 18, 2 }, new[] { 4, 8, 16, 32 }, 12, height, width, dropPath, channels),
            Mask2FormerModelSize.SwinLarge => Common.MultiScaleBackboneConfiguration.Swin(192, new[] { 2, 2, 18, 2 }, new[] { 6, 12, 24, 48 }, 12, height, width, dropPath, channels),
            _ => Common.MultiScaleBackboneConfiguration.Swin(96, new[] { 2, 2, 6, 2 }, new[] { 3, 6, 12, 24 }, 7, height, width, dropPath, channels),
        };
        return new Common.Mask2FormerNetworkConfiguration { Backbone = backbone, Classes = classes, Queries = queries };
    }

    private Common.Mask2FormerNetworkConfiguration Configuration()
    {
        var configuration = _options.ArchitectureOverride
            ?? PaperConfiguration(_options.ModelSize, _numClasses, _options.NumQueries, _height, _width, _channels, _options.DropRate);
        if (_options.ArchitectureScale is { } scale) configuration = configuration.Scaled(scale);
        return configuration with { Classes = _numClasses, Queries = _options.NumQueries };
    }

    /// <summary>
    /// Runs a forward pass to produce per-class segmentation scores.
    /// </summary>
    /// <param name="input">Input image tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>Mask2Former's semantic-inference scores <c>[B, K, H, W]</c> (or <c>[K, H, W]</c>).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The image passes through the backbone encoder to extract multi-scale
    /// features, then through the pixel decoder for feature refinement, and finally through the
    /// transformer decoder where learned queries predict segment masks and class labels using
    /// masked cross-attention.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (!_useNativeMode) return PredictOnnx(input);
        return Forward(input);
    }

    /// <inheritdoc />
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
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    /// <remarks>A loss configured after construction replaces the set-prediction objective, as the constructor's does.</remarks>
    private protected override void OnLossFunctionConfigured(ILossFunction<T> lossFunction) => _lossFunction = lossFunction;

    /// <summary>
    /// Trains with Mask2Former's set-prediction loss when no loss function was given to the constructor.
    /// </summary>
    /// <remarks>
    /// The target is the semantic segmentation <c>[B, K, H, W]</c> (or a <c>[B, H, W]</c> class-index map); every class
    /// present in an image is one ground-truth segment, sampled to the 1/4 mask-feature grid. Queries are matched by the
    /// Hungarian algorithm on <c>2 (-p_class) + 5 BCE + 5 Dice</c>; matched queries learn the class and mask, unmatched
    /// queries learn no-object (weight 0.1), and the initial queries' and every decoder layer's prediction are supervised.
    /// </remarks>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
    {
        if (!TrainsSetPredictionLoss) return false;
        if (!_useNativeMode) throw new NotSupportedException("Training is not supported in ONNX inference mode.");
        TrainWithCustomObjective(input, expected, SetPredictionLoss, Optimizer);
        return true;
    }

    /// <summary>Whether Train runs the set-prediction loss (no loss function was given and the native network exists)
    /// rather than the standard step on the configured loss.</summary>
    private bool TrainsSetPredictionLoss => _lossFunction is null && _network is not null;

    /// <summary>The model trains a supervised objective: the set-prediction loss against the semantic target.</summary>
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    /// <inheritdoc/>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <summary>The objective Train descends: the set-prediction loss, or the standard objective of the loss function
    /// given to the constructor.</summary>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
        => Common.Mask2FormerNetwork<T>.EvaluateTrainingObjective(this, TrainsSetPredictionLoss ? SetPredictionLoss : null, input, target);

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

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var onnxInput = CvTensorOps<T>.ToOnnxFloat(input);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "pixel_values";
        using var results = _onnxSession.Run(new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) });
        var outputTensor = results.First().AsTensor<float>();
        var result = CvTensorOps<T>.FromOnnxFloat(outputTensor);
        if (!hasBatch) result = RemoveBatchDimension(result);
        return result;
    }

    /// <summary>
    /// Builds the backbone, the MSDeformAttn pixel decoder and the masked-attention transformer decoder.
    /// </summary>
    protected override void InitializeLayers()
    {
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        Common.IMultiScaleBackbone<T>? supplied = null;
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            if (Layers.Count == 0) Layers.AddRange(Architecture.Layers);
            if (!SuppliesBackbone(_options.CustomLayerRole))
            {
                _encoderLayerEnd = Architecture.Layers.Count / 2;
                return;
            }

            supplied = SuppliedBackbone();
        }

        var layers = new List<LayerBase<T>>();
        _network = new Common.Mask2FormerNetwork<T>(Engine, layers, Configuration(),
            _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42), supplied);
        Layers.AddRange(layers);
        _encoderLayerEnd = Layers.Count;
        // Layout 1 is this native network (with the pixel decoder's registered encoder). A checkpoint without the entry
        // was saved by the earlier sequential layer chain, whose values do not map onto this network: refuse it rather
        // than restore layers the forward never reads. Requiring the entry refuses such a checkpoint (with or without a
        // declared-state block) in the before-parameters check, so the model's layers are not replaced first.
        DeclaredState.DeclareLayoutVersion("Mask2Former.$nativeNetwork", NativeLayoutVersion, saved =>
        {
            if (saved < NativeLayoutVersion)
                throw new InvalidDataException(
                    $"This Mask2Former checkpoint uses layout version {saved} (the sequential layer chain of earlier releases); "
                    + $"this release reads layout {NativeLayoutVersion} (the native Mask2Former network). Retrain or re-export it.");
        });
        DeclaredState.RequiredInPayload("Mask2Former.$nativeNetwork");
    }

    private const int NativeLayoutVersion = 1;

    /// <summary>Registers the pixel decoder's deformable encoder layers, which are parameter modules rather than layers.</summary>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent("mask2former-pixel-decoder-encoder", new DelegatingCvParameterModule<T>(EncoderParameterSources));
    }

    private IEnumerable<AiDotNet.Interfaces.IParameterSource<T>?> EncoderParameterSources()
        => _network is null ? Enumerable.Empty<AiDotNet.Interfaces.IParameterSource<T>?>() : _network.PixelDecoder.EncoderLayers;

    /// <summary>Resolves the lazy layers through one real forward: the network is not a sequential layer chain.</summary>
    protected override void ResolveLazyLayerShapes()
    {
        if (_lazyShapesResolved) return;
        if (_network is null) { base.ResolveLazyLayerShapes(); return; }
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using (InferenceMode.Enter())
        {
            _network.Forward(new Tensor<T>(new[] { 1, _channels, _height, _width }));
        }
        _lazyShapesResolved = true;
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => _network is null ? base.GetNamedLayerActivations(input) : ObservedLayerActivations(input.Rank == 4 ? input : AddBatchDimension(input));

    /// <summary>
    /// Collects model metadata.
    /// </summary>
    /// <returns>Model metadata with configuration and serialized data.</returns>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "Mask2Former" }, { "Description", "Mask2Former Universal Segmentation" },
                { "InputHeight", _height }, { "InputWidth", _width }, { "InputChannels", _channels },
                { "NumClasses", _numClasses }, { "NumQueries", _options.NumQueries },
                { "ModelSize", _options.ModelSize.ToString() }, { "DecoderDim", _network?.Configuration.Dim ?? 256 },
                { "DropRate", _options.DropRate }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc />
    public override PanopticSegmentationResult<T> SegmentPanoptic(Tensor<T> image)
        => SegmentPanopticFromSemanticPrediction(image);
}
