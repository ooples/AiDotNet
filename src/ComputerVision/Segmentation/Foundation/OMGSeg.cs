using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// OMG-Seg: Is One Model Good Enough For All Segmentation?
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> OMG-Seg answers "yes" — one model handles over 10 segmentation tasks with
/// only 70M trainable parameters. Instead of training separate models for semantic, instance, panoptic,
/// video, interactive, and open-vocabulary segmentation, OMG-Seg uses task-specific queries to switch
/// between tasks at inference time.
///
/// Common use cases:
/// - Multi-task segmentation systems needing many task types
/// - Resource-constrained environments where one model must serve all needs
/// - Research comparing different segmentation paradigms
/// - Production systems with diverse segmentation requirements
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Shared transformer backbone with task-specific query embeddings
/// - Each task type has its own set of queries that specialize during training
/// - Supports image (semantic, instance, panoptic) and video segmentation
/// - Open-vocabulary capability through text-conditioned queries
/// - Only 70M trainable parameters with frozen backbone
/// </para>
/// <para>
/// <b>Architecture:</b> the native model builds the official lxtGH/OMG-Seg network (close-set config
/// <c>omg_convl_coco_vid_ade_yt19_yt21_vip_city.py</c>): the CLIP ConvNeXt trunk (ConvNeXt-L 192-384-768-1536, depths
/// 3-3-27-3; ConvNeXt-B for the Base size), mmdet's MSDeformAttn pixel decoder (6 layers, 256 wide, FFN 1024), the
/// 9-layer masked-attention decoder (300 queries, FFN 2048) and the CLIP-space classifier (mask-pooled features plus
/// the query, a 3-layer projection, cosine similarity to fixed class embeddings at logit scale 100). Without CLIP's
/// text tower the class embeddings are the reference's fixed orthogonal fallback rather than encoded class names.
/// It trains with the Mask2Former set-prediction loss unless a loss function is supplied.
/// </para>
/// <para>
/// <b>Reference:</b> Li et al., "OMG-Seg: Is One Model Good Enough For All Segmentation?", CVPR 2024.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an OMG-Seg model for multi-task segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 150);
/// var model = new OMGSeg&lt;double&gt;(architecture, options: new OMGSegOptions { NumClasses = 150 });
///
/// // Or load a pre-trained ONNX model for unified segmentation
/// var onnxModel = new OMGSeg&lt;double&gt;(architecture, "omgseg.onnx", options: new OMGSegOptions { NumClasses = 150 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("OMG-Seg: Is One Model Good Enough For All Segmentation?", "https://arxiv.org/abs/2401.10229", Year = 2024, Authors = "Li et al.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 0.0001, WeightDecay = 0.05, Beta1 = 0.9, Beta2 = 0.999, Epsilon = 1e-8,
                MaxGradientNorm = 0.01, WarmupSteps = 500,
                Schedule = LearningRateSchedulerType.MultiStep, DecayRate = 0.1, MilestoneFractions = [8.0 / 12, 11.0 / 12],
                Source = "lxtGH/OMG-Seg seg/configs/_base_/schedules/schedule_12e.py (inherited by "
                        + "m2_train_close_set/omg_convl_coco_vid_ade_yt19_yt21_vip_city.py): AdamW lr 0.0001, weight_decay 0.05, "
                        + "eps 1e-8, betas (0.9, 0.999); LinearLR warmup from 0.001x over 500 iterations, then MultiStepLR "
                        + "x0.1 at epochs 8 and 11 of 12; clip_grad max_norm 0.01; paramwise backbone lr_mult 0.1 (the CLIP "
                        + "backbone is trained, fix=False), no decay on query_embed, query_feat, level_embed and norms "
                        + "(the last two built by the model's DetectronSolver).")]
public partial class OMGSeg<T> : Common.PanopticSegmentationBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly OMGSegOptions _options;

    // Only OMG-Seg's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from PanopticSegmentationBase -> SegmentationModelBase.
    // The caller's loss argument, kept verbatim (including null) so the clone plan replays null rather than
    // NeuralNetworkBase.LossFunction's resolved default: a clone then still trains the set-prediction loss.
    private ILossFunction<T>? _lossFunction;
    private OMGSegNetwork<T>? _network;

    // Draws the set-prediction loss's sampled points. The network shares this instance; as the model's own field it is part
    // of the model's state, so a clone or a restored checkpoint continues the stream.
    private Random? _trainingRandom;
    private bool _lazyShapesResolved;

    internal bool UseNativeMode => _useNativeMode;
    internal OMGSegModelSize ModelSize => _options.ModelSize;

    /// <summary>The native network, or null for custom layers or ONNX.</summary>
    internal OMGSegNetwork<T>? Network => _network;

    /// <summary>
    /// Initializes OMG-Seg in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer.</param>
    /// <param name="lossFunction">Loss function. When omitted the model trains with the Mask2Former set-prediction loss
    /// OMG-Seg uses.</param>
    /// <param name="options">Optional model options.</param>
    public OMGSeg(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        OMGSegOptions? options = null)
        : this(options ?? new OMGSegOptions(), architecture, optimizer, lossFunction)
    {
    }

    private OMGSeg(
        OMGSegOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction)

        // The base resolves height/width/channels/options.NumClasses/native-mode from the architecture, and
        // defaults `optimizer` LAZILY via CreateDefaultOptimizer().
        : base(architecture, optimizer, Common.IgnoreIndexCrossEntropyLoss<T>.Resolve(lossFunction, options.IgnoreIndex, options.NumClasses), options.NumClasses,
               Math.Max(1, options.NumClasses / 3), options.NumClasses - Math.Max(1, options.NumClasses / 3))
    {
        options.Validate();
        _options = options;
        Options = _options;
        _lossFunction = lossFunction;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes OMG-Seg in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    public OMGSeg(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        OMGSegOptions? options = null)
        : this(options ?? new OMGSegOptions(), architecture, onnxModelPath)
    {
    }

    private OMGSeg(
        OMGSegOptions options,
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath)
        : base(architecture, onnxModelPath, options.NumClasses,
               Math.Max(1, options.NumClasses / 3), options.NumClasses - Math.Max(1, options.NumClasses / 3))
    {
        options.Validate();
        _options = options;
        Options = _options;
        InitializeLayers();
    }

    /// <summary>The width of the CLIP text space the classifier compares with (ConvNeXt-B: 640, ConvNeXt-L: 768).</summary>
    internal static int TextDim(OMGSegModelSize size) => size == OMGSegModelSize.Large ? 768 : 640;

    /// <summary>
    /// The paper configuration (seg/configs/m2_train_close_set/omg_convl_*.py): the CLIP ConvNeXt trunk (ConvNeXt-B 128 or
    /// ConvNeXt-L 192, depths 3-3-27-3), mmdet's MSDeformAttn pixel decoder (bias-free input projections) and the 9-layer
    /// masked-attention decoder (300 queries) without a linear class head.
    /// </summary>
    internal static Common.Mask2FormerNetworkConfiguration PaperConfiguration(OMGSegModelSize size, int classes, int queries, int channels = 3)
        => new()
        {
            Backbone = Common.MultiScaleBackboneConfiguration.ConvNeXt(size == OMGSegModelSize.Large ? 192 : 128, new[] { 3, 3, 27, 3 }, channels),
            Classes = classes,
            Queries = queries,
            LinearClassHead = false,
            InputProjectionBias = false,
        };

    private Common.Mask2FormerNetworkConfiguration Configuration()
    {
        var configuration = _options.ArchitectureOverride ?? PaperConfiguration(_options.ModelSize, _numClasses, _options.NumQueries, _channels);
        if (_options.ArchitectureScale is { } scale) configuration = configuration.Scaled(scale);
        return configuration with { Classes = _numClasses, Queries = _options.NumQueries, LinearClassHead = false, InputProjectionBias = false };
    }

    /// <summary>The CLIP text-space width: the override, else the size's, narrowed by the architecture scale.</summary>
    private int TextSpaceDim()
        => _options.TextDimOverride ?? (_options.ArchitectureScale is { } scale ? scale.Narrow(TextDim(_options.ModelSize)) : TextDim(_options.ModelSize));

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? Forward(input) : PredictOnnx(input);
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

    /// <summary>
    /// OMG-Seg's solver (seg/configs/_base_/schedules/schedule_12e.py optim_wrapper): AdamW at 1e-4 with weight decay
    /// 0.05, the backbone at 0.1x, no decay on the query and level embeddings and on normalization parameters, and
    /// gradient-norm clipping at 0.01 - the detectron2-style solver the Mask2Former family shares.
    /// </summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        if (_network is null) return base.CreateDefaultOptimizer();
        var solver = new Common.DetectronSolver(1e-4, 0.05, BackboneMultiplier: 0.1, ClipValue: 0.01, NoNormDecay: true, NoEmbeddingDecay: true);
        return PaperOptimizerFactory.VerifyHandBuilt(this,
            _network.Image.CreateSolver(solver, CollectShapedTrainableParameters(), Layers, LayersIncludingComponents()));
    }

    /// <inheritdoc />
    /// <remarks>A loss configured after construction replaces the set-prediction objective, as the constructor's does.</remarks>
    private protected override void OnLossFunctionConfigured(ILossFunction<T> lossFunction) => _lossFunction = lossFunction;

    /// <summary>Trains with the Mask2Former set-prediction loss when no loss function was given to the constructor.</summary>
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

    /// <summary>The set-prediction loss of one training batch.</summary>
    internal Tensor<T> SetPredictionLoss(Tensor<T> input, Tensor<T> expected)
    {
        var network = _network ?? throw new InvalidOperationException("The native network is not initialized.");
        bool hasBatch = input.Rank == 4;
        var batched = hasBatch ? input : AddBatchDimension(input);
        var target = hasBatch ? expected : Engine.Reshape(expected, new[] { 1 }.Concat(expected.Shape.ToArray()).ToArray());
        return Common.Mask2FormerNetwork<T>.SetPredictionLoss(Engine, network.Forward(batched), target, _numClasses, _options.IgnoreIndex,
            network.Image.TrainingRandom);
    }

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

    /// <summary>Builds the ConvNeXt backbone, the pixel decoder, the transformer decoder and the CLIP-space classifier.</summary>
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
        int seed = _options.Seed ?? 42;
        _network = new OMGSegNetwork<T>(Engine, layers, Configuration(), TextSpaceDim(),
            _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed), supplied);
        Layers.AddRange(layers);
        _encoderLayerEnd = Layers.Count;
    }

    /// <summary>Registers the pixel decoder's deformable encoder layers, which are parameter modules rather than layers.</summary>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent("omgseg-pixel-decoder-encoder", new DelegatingCvParameterModule<T>(EncoderParameterSources));
    }

    private IEnumerable<AiDotNet.Interfaces.IParameterSource<T>?> EncoderParameterSources()
        => _network is null ? Enumerable.Empty<AiDotNet.Interfaces.IParameterSource<T>?>() : _network.Image.PixelDecoder.EncoderLayers;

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

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "OMGSeg" }, { "InputHeight", _height }, { "InputWidth", _width },
                { "InputChannels", _channels }, { "NumClasses", _numClasses },
                { "NumQueries", _options.NumQueries }, { "ModelSize", _options.ModelSize.ToString() },
                { "DecoderDim", _network?.Image.Configuration.Dim ?? 256 }, { "UseNativeMode", _useNativeMode },
                { "NumLayers", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc />
    public override PanopticSegmentationResult<T> SegmentPanoptic(Tensor<T> image)
        => SegmentPanopticFromSemanticPrediction(image);
}

/// <summary>
/// OMG-Seg's network (lxtGH/OMG-Seg <c>Mask2FormerVideoHead</c> with <c>sphere_cls</c>): the Mask2Former network without
/// a linear class head, and the CLIP-space classifier. Each query's embedding is the mask-pooled mask feature
/// (<c>mask_pool</c> under its detached binary mask, then <c>mask_pooling_proj</c>: LayerNorm + Linear) plus the
/// normalized query, mapped by <c>cls_proj</c> (a 3-layer MLP) to the CLIP text space; the class logits are
/// <c>exp(4.6052)</c> times its cosine similarity to the fixed class embeddings, with an all-zero background embedding.
/// </summary>
internal sealed class OMGSegNetwork<T>
{
    /// <summary>The fixed logit scale <c>exp(log(1 / 0.01))</c>.</summary>
    internal const double LogitScale = 100.0;

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly LayerNormalizationLayer<T> _poolNorm;
    private readonly DenseLayer<T> _poolProjection;
    private readonly DenseLayer<T> _class1;
    private readonly DenseLayer<T> _class2;
    private readonly DenseLayer<T> _class3;

    public OMGSegNetwork(IEngine engine, List<LayerBase<T>> layers, Common.Mask2FormerNetworkConfiguration configuration, int textDim, Random random,
        Common.IMultiScaleBackbone<T>? suppliedBackbone = null)
    {
        _constructionEngine = engine;
        Image = new Common.Mask2FormerNetwork<T>(engine, layers, configuration, random, suppliedBackbone);
        if (Image.Backbone is Common.ConvNeXtMultiScaleBackbone<T> convNeXt) convNeXt.InitializeLayerScale(1e-6);
        int d = configuration.Dim;
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        IActivationFunction<T> relu = new AiDotNet.ActivationFunctions.ReLUActivation<T>();
        _poolNorm = Own(new LayerNormalizationLayer<T>(d));
        _poolProjection = Own(new DenseLayer<T>(d));
        _class1 = Own(new DenseLayer<T>(d, relu));
        _class2 = Own(new DenseLayer<T>(d, relu));
        _class3 = Own(new DenseLayer<T>(textDim));
        ClassEmbeddings = FixedClassEmbeddings(configuration.Classes, textDim, random);
    }

    public Common.Mask2FormerNetwork<T> Image { get; }

    /// <summary>
    /// The class embeddings <c>[E, K + 1]</c>, unit columns for the classes and a zero background column. OMG-Seg reads
    /// them from CLIP's text encoder on the class names; without a text encoder they are the reference's fallback, a
    /// fixed orthogonal set (<c>torch.nn.init.orthogonal_</c> when no classifier file is named).
    /// </summary>
    internal Tensor<T> ClassEmbeddings { get; set; }

    /// <summary>
    /// Sets the class embeddings from CLIP's text embeddings of the class names <c>[K, E]</c> (normalized), with the
    /// zero background column appended, as OMG-Seg reads them from its class-embedding file.
    /// </summary>
    internal void SetClassTextEmbeddings(Tensor<T> embeddings)
    {
        int k = ClassEmbeddings.Shape[1] - 1, e = ClassEmbeddings.Shape[0];
        if (embeddings.Rank != 2 || embeddings.Shape[0] != k || embeddings.Shape[1] != e)
            throw new ArgumentException($"Expected class text embeddings [{k}, {e}].", nameof(embeddings));
        // Class embeddings are part of the model and outlive the caller's training arena.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var normalized = Common.MaskClassificationOps.NormalizeAxis(embeddings, 1);
        ClassEmbeddings = _engine.TensorConcatenate(new[] { _engine.TensorTranspose(normalized), new Tensor<T>(new[] { e, 1 }) }, 1);
    }

    /// <summary>OMG-Seg's parameter count: the network plus the mask-pooling projection and the class projection.</summary>
    internal static long ParameterCount(Common.Mask2FormerNetworkConfiguration configuration, int textDim)
    {
        long d = configuration.Dim;
        return configuration.ParameterCount() + 2 * d + (d * d + d) + 2 * (d * d + d) + (d * textDim + textDim);
    }

    public IReadOnlyList<Common.Mask2FormerPrediction<T>> Forward(Tensor<T> image)
    {
        var (maskFeatures, levels) = Image.Encode(image);
        return Decode(maskFeatures, levels);
    }

    /// <summary>The classified decoder predictions on given mask features and memory levels.</summary>
    public IReadOnlyList<Common.Mask2FormerPrediction<T>> Decode(Tensor<T> maskFeatures, IReadOnlyList<Common.Mask2FormerMemoryLevel<T>> levels)
    {
        int b = maskFeatures.Shape[0], d = maskFeatures.Shape[1], hw = maskFeatures.Shape[2] * maskFeatures.Shape[3];
        var pixels = _engine.TensorPermute(_engine.Reshape(maskFeatures, new[] { b, d, hw }), new[] { 0, 2, 1 }); // [B, HW, D]
        return Image.Decode(maskFeatures, levels).Select(prediction => Classify(prediction, pixels)).ToList();
    }

    private Common.Mask2FormerPrediction<T> Classify(Common.Mask2FormerPrediction<T> prediction, Tensor<T> pixels)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var detached = _engine.StopGradient(prediction.MaskLogits);
        var binary = _engine.TensorGreaterThan(detached, Tensor<T>.CreateDefault(detached.Shape.ToArray(), ops.Zero));
        var area = _engine.TensorAddScalar(_engine.ReduceSum(binary, new[] { 2 }, true), ops.FromDouble(1e-8));
        var weights = _engine.TensorDivide(binary, _engine.TensorBroadcastTo(area, binary.Shape.ToArray()));
        var pooled = _engine.TensorMatMul(weights, pixels);                                           // [B, N, D]
        var projected = Rows(_poolProjection, Rows(_poolNorm, pooled));
        var embedding = Rows(_class3, Rows(_class2, Rows(_class1, _engine.TensorAdd(projected, prediction.Queries))));
        var logits = _engine.TensorMultiplyScalar(
            _engine.TensorMatMul(Common.MaskClassificationOps.NormalizeAxis(embedding, 2), ClassEmbeddings), ops.FromDouble(LogitScale));
        return prediction.WithClassLogits(logits);
    }

    private static Tensor<T> Rows(ILayer<T> layer, Tensor<T> x) => Common.KMaXTransformerDecoder.Rows(layer, x);

    internal static Tensor<T> FixedClassEmbeddings(int classes, int dim, Random random)
    {
        var engine = AiDotNetEngine.Current;
        // Class embeddings are part of the model and outlive the caller's training arena.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var columns = Common.TextEmbeddingClassifier.FixedUnitColumns<T>(classes, dim, random);
        return engine.TensorConcatenate(new[] { columns, new Tensor<T>(new[] { dim, 1 }) }, 1);       // zero background column
    }
}
