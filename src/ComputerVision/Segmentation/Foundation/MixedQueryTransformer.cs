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
/// MixedQueryTransformer (MQ-Former): Dynamic Query Melding for Multi-Dataset Segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> MixedQueryTransformer scales mask-based segmentation across multiple diverse datasets
/// by dynamically melding (fusing) instance queries and stuff queries through cross-attention. This
/// allows the model to generalize well across different segmentation benchmarks without dataset-specific
/// fine-tuning.
///
/// Common use cases:
/// - Multi-dataset panoptic segmentation
/// - Cross-domain segmentation transfer
/// - Production systems trained on diverse data sources
/// - Research in universal segmentation scaling
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Dynamic query melding: instance and stuff queries interact via cross-attention layers
/// - Multi-dataset training with unified query representations
/// - Backbone: ResNet-50 or Swin-L transformer
/// - Built on Mask2Former architecture with query interaction extensions
/// </para>
/// <para>
/// <b>Reference:</b> "MixedQueryTransformer: Dynamic Query Melding for Multi-Dataset Segmentation", CVPR 2025.
/// </para>
/// <para>
/// <b>Implementation status:</b> the native layers are MQ-Former's architecture (Wang et al. 2024, Sec. 3-4, whose
/// hyperparameters follow Mask DINO): a Swin-B image encoder by default (Swin-L or ResNet-50 selectable); a segmentation
/// encoder that is Mask DINO's 6-layer multi-scale deformable encoder with a stride-4 FPN; and a decoder over mixed
/// queries, 300 conditional queries selected from the encoder's highest-scoring region proposals plus 100 learnable
/// queries, refined with their boxes by 9 deformable decoder layers that predict class, box and dot-product mask. As in
/// the paper, every label is text: the class head projects each query into the CLIP text space and scores it against the
/// text embeddings of the labels (<see cref="MixedQueryTransformerOptions.ClassNames"/>, encoded as given -- the paper
/// names no prompt template), with sigmoid focal-loss classification and no background embedding (unmatched queries are
/// negatives of every class). The paper states only "the dot-product between the class embedding and text embedding"
/// and releases no code, so the head's form is taken from the open-vocabulary Mask DINO it follows (OpenSeeD, the same
/// head as X-Decoder): a bias-free <c>class_embed</c> from the 256-wide queries into the 512-wide CLIP-B text space,
/// both sides L2-normalized, times <c>exp(logit_scale)</c> with <c>logit_scale</c> learned from 1. The CLIP text tower
/// is supplied by the <c>textEncoder</c> constructor (frozen, not counted); without one the label embeddings are a fixed
/// orthonormal set. The synthetic mask/caption augmentation is a training-data method and is not part of the model.
/// </para>
/// <para>Native checkpoints must include the registered deformable encoder and decoder weights.
/// Compatible layouts load in place. Use the original release to open older checkpoints whose
/// weights cannot be mapped to this graph. Loading such a checkpoint throws <see cref="System.IO.InvalidDataException"/>.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a MixedQueryTransformer model for multi-dataset panoptic segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 133);
/// var model = new MixedQueryTransformer&lt;double&gt;(architecture, options: new MixedQueryTransformerOptions { NumClasses = 133 });
///
/// // Or load a pre-trained ONNX model for cross-dataset segmentation
/// var onnxModel = new MixedQueryTransformer&lt;double&gt;(architecture, "querymeldnet.onnx", options: new MixedQueryTransformerOptions { NumClasses = 133 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ResearchPaper("Mixed-Query Transformer: A Unified Image Segmentation Architecture",
    "https://arxiv.org/abs/2404.04469",
    Year = 2024,
    Authors = "Pei Wang, Zhaowei Cai, Hao Yang, Ashwin Swaminathan, R. Manmatha, Stefano Soatto")]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PaperOptimizer(OptimizerKind.AdamW, WeightDecay = 0.05, WarmupSteps = 10, MaxGradientNorm = 0.01,
                DecayRate = 0.1, MilestoneFractions = [0.9, 0.95],
                Schedule = LearningRateSchedulerType.MultiStep,
                Source = "Xu et al. 2024, Sec. 4: AdamW with a weight decay of 0.05, 10 warmup "
                        + "iterations, and the learning rate decayed at 0.9 and 0.95 of training. No "
                        + "single learning rate is declared because the paper gives a base rate of 2e-4 "
                        + "for the segmentation encoder and decoder and 2e-5 for the backbone, and this "
                        + "model builds one optimizer over both. The decay factor is not stated, so the "
                        + "library default of 0.1 applies and is declared explicitly. The paper states no "
                        + "gradient clipping and has no official code, so the full-model clip at 0.01 is "
                        + "Mask DINO's (Base-COCO-InstanceSegmentation.yaml SOLVER.CLIP_GRADIENTS), the recipe it builds on.")]
public partial class MixedQueryTransformer<T> : Common.PanopticSegmentationBase<T>, AiDotNet.Interfaces.ITrainingObjectiveProvider<T>
{
    private readonly MixedQueryTransformerOptions _options;

    #region Fields

    // Only MixedQueryTransformer's OWN configuration lives here. _height, _width, _channels,
    // _numClasses, _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and
    // _encoderLayerEnd all come from PanopticSegmentationBase -> SegmentationModelBase.
    private readonly int _numQueries;
    private readonly MixedQueryTransformerModelSize _modelSize;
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
    // The frozen CLIP text encoder that embeds the labels; null uses the fixed table. Retained so the clone plan replays
    // the text-encoder constructor.
    private readonly AiDotNet.VisionLanguage.Interfaces.ITextEncoder<T>? _textEncoder;
    private bool _usesSetPredictionLoss => _lossFunction is null;

    #endregion

    #region Properties

    // SupportsTraining, NumClasses, InputHeight, InputWidth and IsOnnxMode are inherited from
    // SegmentationModelBase and say exactly the same thing.
    internal bool UseNativeMode => _useNativeMode;
    internal MixedQueryTransformerModelSize ModelSize => _modelSize;

    /// <summary>The native network, or null for custom layers or ONNX.</summary>
    internal Common.MaskDinoNetwork<T>? Network => _network;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes MixedQueryTransformer in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function (default: CrossEntropyLoss).</param>
    /// <param name="numClasses">Number of output classes (default: 133 for COCO panoptic).</param>
    /// <param name="numQueries">Number of melded queries (default: 200).</param>
    /// <param name="modelSize">Backbone size (default: R50).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable MixedQueryTransformer. The 200 queries are split between
    /// instance queries (for countable objects) and stuff queries (for uncountable regions like sky),
    /// and then melded via cross-attention for improved multi-dataset performance.
    /// </para>
    /// </remarks>
    // The shipped optional-argument constructor is kept (binary compatibility) beside the wider text-encoder one.
#pragma warning disable RS0027
    public MixedQueryTransformer(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        MixedQueryTransformerOptions? options = null)
        : this(options ?? new MixedQueryTransformerOptions(), architecture, null, optimizer, lossFunction)
    {
    }
#pragma warning restore RS0027

    /// <summary>
    /// Initializes MixedQueryTransformer in native (trainable) mode with the CLIP text encoder that embeds the labels, as
    /// MQ-Former scores every query against the text embeddings of <see cref="MixedQueryTransformerOptions.ClassNames"/>.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">The frozen CLIP text encoder; its width is the text space.</param>
    /// <param name="optimizer">Gradient-based optimizer (null: AdamW).</param>
    /// <param name="lossFunction">Loss function (null: the set-prediction loss).</param>
    /// <param name="options">Optional model options; <see cref="MixedQueryTransformerOptions.ClassNames"/> names the classes.</param>
    public MixedQueryTransformer(
        NeuralNetworkArchitecture<T> architecture,
        AiDotNet.VisionLanguage.Interfaces.ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction,
        MixedQueryTransformerOptions? options)
        : this(options ?? new MixedQueryTransformerOptions(), architecture,
               textEncoder ?? throw new ArgumentNullException(nameof(textEncoder)), optimizer, lossFunction)
    {
    }

    // The clone generator can replay this constructor even before lazy optimizer creation and
    // when the default set-prediction loss is represented by a null loss function.
    internal MixedQueryTransformer(
        MixedQueryTransformerOptions options,
        NeuralNetworkArchitecture<T> architecture,
        AiDotNet.VisionLanguage.Interfaces.ITextEncoder<T>? textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)

        // The base resolves height/width/channels/options.NumClasses/native-mode from the architecture, and
        // defaults `optimizer` LAZILY via CreateDefaultOptimizer() - which is why null is passed
        // straight through instead of `optimizer ?? new AdamWOptimizer<...>(this)`, an expression
        // that cannot appear in a constructor initializer.
        : base(architecture, optimizer, Common.IgnoreIndexCrossEntropyLoss<T>.Resolve(lossFunction, options.IgnoreIndex, options.NumClasses), options.NumClasses,
               Math.Max(1, options.NumClasses / 3), options.NumClasses - Math.Max(1, options.NumClasses / 3))
    {
        options.Validate();
        _options = options;
        Options = _options;
        // The network clips at the solver's full-model norm, so the step has one bound and not min(MaxGradNorm, 1).
        MaxGradNorm = NumOps.FromDouble(options.MaxGradNorm);
        _numQueries = options.NumQueries;
        _modelSize = options.ModelSize;

        _lossFunction = lossFunction;
        _textEncoder = textEncoder;
        _configuration = CreateConfiguration(options, _height, _width, _channels, textEncoder?.TextEmbeddingDimension);
        InitializeLayers();
    }

    /// <inheritdoc />
    /// <remarks>
    /// THE PAPER'S RATE, NOT THE LIBRARY DEFAULT. Constructed with no options this trained at
    /// InitialLearningRate = 1e-3, ten times the published rate and unreachable by a caller.
    /// <para>
    /// This lives in the hook rather than in the constructor because the base builds the optimizer
    /// LAZILY - assigning the field directly in the constructor is what the re-parenting removed, and
    /// re-adding it here would have been overwritten the first time the base resolved its own. The
    /// rate itself is preserved exactly; only where it is applied has moved.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Initializes MixedQueryTransformer in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="numClasses">Number of output classes (default: 133).</param>
    /// <param name="numQueries">Number of melded queries (default: 200).</param>
    /// <param name="modelSize">Backbone size for metadata (default: R50).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained MixedQueryTransformer from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
#pragma warning disable RS0027
    public MixedQueryTransformer(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        MixedQueryTransformerOptions? options = null)
        : this(options ?? new MixedQueryTransformerOptions(), architecture, onnxModelPath)
    {
    }
#pragma warning restore RS0027

    private MixedQueryTransformer(
        MixedQueryTransformerOptions options,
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
        _numQueries = options.NumQueries;
        _modelSize = options.ModelSize;

        _configuration = CreateConfiguration(options, _height, _width, _channels);

        InitializeLayers();
    }

    #endregion

    #region Public Methods

    /// <summary>
    /// Runs a forward pass through MixedQueryTransformer for multi-dataset segmentation.
    /// </summary>
    /// <param name="input">The input image tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>Per-pixel segmentation logits tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pass an image to get segmentation predictions with melded queries.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? Forward(input) : PredictOnnx(input);
    }

    #endregion

    #region Private Methods

    /// <summary>
    /// MQ-Former's network for <paramref name="options"/> (Wang et al. 2024, Sec. 4.1; hyperparameters follow Mask DINO):
    /// the Swin-B (default), Swin-L or R50 image encoder, Mask DINO's segmentation encoder and the mixed-query decoder
    /// (300 conditional queries selected from the encoder's proposals plus 100 learnable queries, 9 layers), and the
    /// text-space class head in <paramref name="textDim"/> (the text encoder's width; CLIP-B's 512 by default).
    /// </summary>
    internal static Common.MaskDinoNetworkConfiguration CreateConfiguration(MixedQueryTransformerOptions options, int height, int width,
        int channels = 3, int? textDim = null)
    {
        if (options.NumLearnableQueries < 0) throw new ArgumentException("NumLearnableQueries must not be negative.", nameof(options));
        var backbone = options.ModelSize switch
        {
            MixedQueryTransformerModelSize.SwinBase => Common.MultiScaleBackboneConfiguration.Swin(128, new[] { 2, 2, 18, 2 }, new[] { 4, 8, 16, 32 }, 12, height, width, 0.3, channels),
            MixedQueryTransformerModelSize.SwinLarge => Common.MultiScaleBackboneConfiguration.Swin(192, new[] { 2, 2, 18, 2 }, new[] { 6, 12, 24, 48 }, 12, height, width, 0.3, channels),
            _ => Common.MultiScaleBackboneConfiguration.ResNet(new[] { 3, 4, 6, 3 }, channels),
        };
        var configuration = options.ArchitectureOverride
            ?? Common.MaskDinoNetworkConfiguration.MaskDino(backbone, options.NumClasses, options.NumQueries, options.NumLearnableQueries);
        return configuration with
        {
            Classes = options.NumClasses,
            Dropout = options.DropRate,
            TextDim = textDim ?? (configuration.TextDim > 0 ? configuration.TextDim : ClipBaseTextDim),
        };
    }

    /// <summary>CLIP-B's text embedding width, the paper's default text encoder.</summary>
    private const int ClipBaseTextDim = 512;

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
    /// MQ-Former's solver: AdamW with weight decay 0.05 and the backbone at a tenth of the rate (the paper's 2e-5 against
    /// 2e-4), over Mask DINO's detectron2 settings it builds on (no decay on normalization and embedding parameters,
    /// full-model gradient clipping at <c>MaxGradNorm</c>, 0.01).
    /// </summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        if (_network is null)
        {
            // Supplied layers have no backbone or embedding groups to tell apart; the configured rate still applies.
            return PaperOptimizerFactory.VerifyHandBuilt(this, WithDefaultGradientClip(CreateAdamWOptimizer(_options.LearningRate, 0.05)));
        }

        var solver = new Common.DetectronSolver(_options.LearningRate, 0.05, BackboneMultiplier: 0.1, ClipValue: _options.MaxGradNorm, NoNormDecay: true, NoEmbeddingDecay: true);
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
    /// Trains with MQ-Former's (Mask DINO's criterion) Hungarian set-prediction loss (focal class, mask and Dice, box L1 and GIoU over the encoder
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
    /// Initializes the encoder and decoder layers for MixedQueryTransformer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In native mode, builds the backbone encoder and query-meld decoder.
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

        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var random = _trainingRandom = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42);
        // The CLIP text embeddings of the labels as given (no prompt template, no background embedding).
        var classEmbeddings = Common.TextEmbeddingClassifier.ClassEmbeddingColumns(_textEncoder, _options.ClassNames,
            _configuration.Classes, "{0}", null, _configuration.TextDim, random, stripDatasetSuffixes: false);
        var layers = new List<LayerBase<T>>();
        _network = new Common.MaskDinoNetwork<T>(Engine, layers, _configuration, random, classEmbeddings, supplied);
        Layers.AddRange(layers);
        _encoderLayerEnd = Layers.Count;
    }

    /// <summary>The label embeddings are model state: a text encoder's output is not re-derivable without the encoder.</summary>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        Common.TextSpaceClassifierHead<T>.DeclareState(state, "MixedQueryTransformer.ClassEmbeddings", () => _network?.TextClassifier);
    }

    // UpdateParameters folded one enumeration the base already folds. Removed under AIDN082.
    /// <summary>
    /// Collects metadata describing this MixedQueryTransformer model's configuration.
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
                { "ModelName", "MixedQueryTransformer" }, { "InputHeight", _height }, { "InputWidth", _width },
                { "InputChannels", _channels }, { "NumClasses", _numClasses },
                { "NumQueries", _numQueries }, { "ModelSize", _modelSize.ToString() },
                { "DecoderDim", _configuration.Dim }, { "UseNativeMode", _useNativeMode },
                { "NumLayers", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    // Dispose is inherited: SegmentationModelBase already disposes _onnxSession and sets _disposed,
    // and MixedQueryTransformer owns no further unmanaged resources.

    #endregion

    #region IPanopticSegmentation Implementation

    // NumClasses, InputHeight, InputWidth, IsOnnxMode, Segment, NumStuffClasses and NumThingClasses
    // are all supplied by SegmentationModelBase / PanopticSegmentationBase.

    /// <inheritdoc/>
    public override PanopticSegmentationResult<T> SegmentPanoptic(Tensor<T> image)
        => SegmentPanopticFromSemanticPrediction(image);

    #endregion
}
