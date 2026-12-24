using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// OneFormer: One Transformer to Rule Universal Image Segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> OneFormer is trained once on panoptic data and can then perform any
/// segmentation task — semantic, instance, or panoptic — by simply providing a text prompt that
/// describes which task to perform. This "one model for all tasks" approach dramatically simplifies
/// deployment compared to maintaining separate models for each task.
///
/// Example usage:
/// - Pass "the task is semantic" to get per-pixel class labels
/// - Pass "the task is instance" to get individual object masks
/// - Pass "the task is panoptic" to get both stuff and thing segments
///
/// Common use cases:
/// - Multi-task segmentation systems needing all three task types
/// - Research comparing segmentation approaches
/// - Production systems where maintaining one model is simpler than three
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Builds on Mask2Former with a text encoder (CLIP-based) for task conditioning
/// - Task-conditioned joint training on panoptic, semantic, and instance data simultaneously
/// - Uses a task-guided query initialization that focuses queries on the specified task
/// - Backbone: Swin-L or DiNAT-L (Dilated Neighborhood Attention Transformer)
/// - SOTA on ADE20K, Cityscapes, and COCO across all three tasks with a single model
/// </para>
/// <para>
/// <b>Architecture:</b> the native model builds the official SHI-Labs/OneFormer network: the Swin-L backbone (window 12,
/// drop path 0.3) or, for <see cref="OneFormerModelSize.DiNATLarge"/>, the DiNAT-L backbone of
/// oneformer_dinat_large_bs16_160k.yaml (embed 192, depths 3-4-18-5, heads 6-12-24-48, 11x11 dilated neighborhood
/// attention with the ADE20K per-block dilations, MLP ratio 2, NAT's convolutional tokenizer and downsamplers, drop
/// path 0.3), Mask2Former's MSDeformAttn pixel decoder, the task token (a 2-layer MLP over the CLIP-BPE ids of
/// "the task is {task}", normalized by the decoder norm), the 2-layer class transformer that turns it into the
/// task-conditioned initial queries, and the 9-layer masked-attention decoder (250 queries, hidden 256, FFN 2048) with a
/// linear <c>K + 1</c> class head and a 3-layer mask MLP. Prediction runs the semantic task through Mask2Former's
/// semantic inference. The training-only text encoder of the query-text contrastive loss is not built.
/// </para>
/// <para>
/// <b>Reference:</b> Jain et al., "OneFormer: One Transformer to Rule Universal Image
/// Segmentation", CVPR 2023.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a OneFormer model for task-conditioned universal segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 150);
/// var model = new OneFormer&lt;double&gt;(architecture, options: new OneFormerOptions { NumClasses = 150 });
///
/// // Or load a pre-trained ONNX model for text-prompted segmentation
/// var onnxModel = new OneFormer&lt;double&gt;(architecture, "oneformer.onnx", options: new OneFormerOptions { NumClasses = 150 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("OneFormer: One Transformer to Rule Universal Image Segmentation", "https://arxiv.org/abs/2211.06220", Year = 2023, Authors = "Jitesh Jain, Jiachen Li, MangTik Chiu, Ali Hassani, Nikita Orlov, Humphrey Shi")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 0.0001, WeightDecay = 0.05, MaxGradientNorm = 0.01,
                Schedule = LearningRateSchedulerType.Polynomial,
                Source = "Jain et al. 2023, Sec. 4 and SHI-Labs/OneFormer configs/ade20k/Base-ADE20K-UnifiedSegmentation.yaml "
                        + "(and the Cityscapes base) SOLVER: AdamW with BASE_LR 0.0001, WEIGHT_DECAY 0.05, WarmupPolyLR with "
                        + "WARMUP_ITERS 0, full-model gradient clipping at CLIP_VALUE 0.01, BACKBONE_MULTIPLIER 0.1 and no decay "
                        + "on norm and embedding parameters (the last two built by the model's DetectronSolver). The "
                        + "polynomial power is not in the yaml (detectron2's POLY_LR_POWER default), so none is declared.")]
public partial class OneFormer<T> : Common.PanopticSegmentationBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly OneFormerOptions _options;

    // Only OneFormer's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from PanopticSegmentationBase -> SegmentationModelBase.
    private readonly int[] _channelDims;
    private readonly int _decoderDim;
    private readonly int[] _depths;
    private readonly int[] _attentionHeads;
    private readonly int _windowSize;
    private readonly int _patchSize;
    private readonly int _mlpRatio;
    // The caller's loss argument, kept verbatim (including null) so the clone plan replays null rather than
    // NeuralNetworkBase.LossFunction's resolved default: a clone then still trains the set-prediction loss.
    private ILossFunction<T>? _lossFunction;
    private OneFormerNetwork<T>? _network;

    // Draws the set-prediction loss's sampled points. The network shares this instance; as the model's own field it is part
    // of the model's state, so a clone or a restored checkpoint continues the stream.
    private Random? _trainingRandom;
    private bool _lazyShapesResolved;

    internal bool UseNativeMode => _useNativeMode;
    internal OneFormerModelSize ModelSize => _options.ModelSize;

    /// <summary>The native network, or null for custom layers or ONNX.</summary>
    internal OneFormerNetwork<T>? Network => _network;

    /// <summary>
    /// Initializes OneFormer in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function. When omitted the model trains with the Mask2Former set-prediction loss
    /// on the semantic task.</param>
    /// <param name="options">Optional model options.</param>
    public OneFormer(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        OneFormerOptions? options = null)
        : this(options ?? new OneFormerOptions(), architecture, optimizer, lossFunction)
    {
    }

    private OneFormer(
        OneFormerOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction)
        : base(architecture, optimizer, Common.IgnoreIndexCrossEntropyLoss<T>.Resolve(lossFunction, options.IgnoreIndex, options.NumClasses) ?? new CrossEntropyWithLogitsLoss<T>(classAxis: 1),
               options.NumClasses, Math.Max(1, options.NumClasses / 3), options.NumClasses - Math.Max(1, options.NumClasses / 3))
    {
        options.Validate();
        _options = options;
        Options = _options;
        _lossFunction = lossFunction;
        // The solver options are validated here, at construction, and the default solver is built lazily (the
        // Optimizer property) once the native network exists. Built here, before InitializeLayers, it found no network
        // and fell back to plain AdamW, so OneFormer trained without detectron2's solver (backbone multiplier, no
        // decay on norms and embeddings) that Mask2Former, on the same network, trains with.
        ValidateSolverOptions(_options);
        _optimizer = optimizer;
        (_channelDims, _depths, _decoderDim) = ResolveModelConfig(options.ModelSize, _options);
        (_attentionHeads, _windowSize, _patchSize, _mlpRatio) = ResolveEncoderConfig(_options, _channelDims);
        InitializeLayers();
    }

    /// <summary>
    /// Initializes OneFormer in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    public OneFormer(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        OneFormerOptions? options = null)
        : this(options ?? new OneFormerOptions(), architecture, onnxModelPath)
    {
    }

    private OneFormer(
        OneFormerOptions options,
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath)
        : base(architecture, onnxModelPath, options.NumClasses,
               Math.Max(1, options.NumClasses / 3), options.NumClasses - Math.Max(1, options.NumClasses / 3))
    {
        options.Validate();
        // The base's ONNX constructor installs a plain CrossEntropyWithLogitsLoss because it has no
        // lossFunction parameter. OneFormer's channel-first output needs classAxis 1, so restore it.
        LossFunction = new CrossEntropyWithLogitsLoss<T>(classAxis: 1);
        _options = options;
        Options = _options;
        (_channelDims, _depths, _decoderDim) = ResolveModelConfig(options.ModelSize, _options);
        (_attentionHeads, _windowSize, _patchSize, _mlpRatio) = ResolveEncoderConfig(_options, _channelDims);
        InitializeLayers();
    }

    /// <summary>Runs the semantic task (Mask2Former's semantic inference of the "the task is semantic" queries).</summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return !_useNativeMode ? PredictOnnx(input) : Forward(input);
    }

    /// <inheritdoc />
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
    {
        if (input.Rank != 3) return (input, target);
        return (AddBatchDimension(input),
            target is not null && target.Rank is 2 or 3 ? AddLeadingBatchDimension(target) : target);
    }

    // configs/ade20k/swin/oneformer_swin_large_bs16_160k.yaml and configs/ade20k/dinat/oneformer_dinat_large_bs16_160k.yaml.
    private static (int[] ChannelDims, int[] Depths, int DecoderDim) GetModelConfig(OneFormerModelSize modelSize)
        => modelSize == OneFormerModelSize.DiNATLarge
            ? ([192, 384, 768, 1536], [3, 4, 18, 5], 256)
            : ([192, 384, 768, 1536], [2, 2, 18, 2], 256);

    /// <summary>DiNAT-L's neighborhood size (<c>KERNEL_SIZE</c>).</summary>
    private const int DiNATKernelSize = 11;

    /// <summary>DiNAT-L's <c>MLP_RATIO</c>.</summary>
    private const int DiNATMlpRatio = 2;

    /// <summary>
    /// DiNAT-L's per-block <c>DILATIONS</c> of the ADE20K config (oneformer_dinat_large_bs16_160k.yaml, 640 crops), the
    /// dataset the defaults follow (150 classes, 250 queries, as the Swin-L preset).
    /// </summary>
    private static int[][] DiNATDilations() => new[]
    {
        new[] { 1, 20, 1 },
        new[] { 1, 5, 1, 10 },
        new[] { 1, 2, 1, 3, 1, 4, 1, 5, 1, 2, 1, 3, 1, 4, 1, 5, 1, 5 },
        new[] { 1, 2, 1, 2, 1 },
    };

    /// <summary>
    /// Builds the optimizer used when the constructor was given none: detectron2's AdamW solver from the options
    /// (configs/ade20k/Base-ADE20K-UnifiedSegmentation.yaml SOLVER: BASE_LR 1e-4, WEIGHT_DECAY 0.05, BACKBONE_MULTIPLIER
    /// 0.1, full-model clipping at 0.01; oneformer/config.py WEIGHT_DECAY_EMBED 0 and detectron2's WEIGHT_DECAY_NORM 0).
    /// </summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        ValidateSolverOptions(_options);

        if (_network is not null)
        {
            var solver = new Common.DetectronSolver(_options.LearningRate, _options.WeightDecay, BackboneMultiplier: 0.1,
                ClipValue: _options.MaxGradientNorm, NoNormDecay: true, NoEmbeddingDecay: true);
            return PaperOptimizerFactory.VerifyHandBuilt(this,
                _network.Image.CreateSolver(solver, CollectShapedTrainableParameters(), Layers, LayersIncludingComponents()));
        }

        return PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    WeightDecay = _options.WeightDecay,
                    EnableGradientClipping = _options.MaxGradientNorm > 0.0,
                    MaxGradientNorm = _options.MaxGradientNorm
                }));
    }

    /// <summary>Checks the solver settings <see cref="CreateDefaultOptimizer"/> reads.</summary>
    private static void ValidateSolverOptions(OneFormerOptions options)
    {
        if (options.LearningRate <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(options.LearningRate), "Learning rate must be positive.");
        if (options.WeightDecay < 0.0)
            throw new ArgumentOutOfRangeException(nameof(options.WeightDecay), "Weight decay cannot be negative.");
        if (options.MaxGradientNorm < 0.0)
            throw new ArgumentOutOfRangeException(nameof(options.MaxGradientNorm), "Maximum gradient norm cannot be negative.");
    }

    private static (int[] ChannelDims, int[] Depths, int DecoderDim) ResolveModelConfig(
        OneFormerModelSize modelSize, OneFormerOptions options)
    {
        var defaults = GetModelConfig(modelSize);
        int[] channelDims = options.ChannelDimensions?.ToArray() ?? defaults.ChannelDims;
        int[] depths = options.StageDepths?.ToArray() ?? defaults.Depths;
        int decoderDim = options.DecoderDimension ?? defaults.DecoderDim;
        ValidateFourPositive(channelDims, nameof(options.ChannelDimensions));
        ValidateFourPositive(depths, nameof(options.StageDepths));
        for (int i = 1; i < channelDims.Length; i++)
        {
            if (channelDims[i] != channelDims[i - 1] * 2)
                throw new ArgumentException("Each OneFormer channel dimension must be twice the preceding stage.", nameof(options.ChannelDimensions));
        }
        if (decoderDim <= 0 || decoderDim % 8 != 0)
            throw new ArgumentOutOfRangeException(nameof(options.DecoderDimension), "Decoder dimension must be a positive multiple of the 8 attention heads.");
        return (channelDims, depths, decoderDim);
    }

    private static (int[] AttentionHeads, int WindowSize, int PatchSize, int MlpRatio) ResolveEncoderConfig(
        OneFormerOptions options, int[] channelDims)
    {
        int[] heads = options.AttentionHeads?.ToArray() ?? [6, 12, 24, 48];
        ValidateFourPositive(heads, nameof(options.AttentionHeads));
        for (int i = 0; i < heads.Length; i++)
        {
            if (channelDims[i] % heads[i] != 0)
                throw new ArgumentException($"Channel dimension {channelDims[i]} must be divisible by attention-head count {heads[i]} at stage {i}.", nameof(options.AttentionHeads));
        }
        if (options.WindowSize <= 0) throw new ArgumentOutOfRangeException(nameof(options.WindowSize));
        if (options.PatchSize <= 0) throw new ArgumentOutOfRangeException(nameof(options.PatchSize));
        if (options.MlpRatio <= 0) throw new ArgumentOutOfRangeException(nameof(options.MlpRatio));
        return (heads, options.WindowSize, options.PatchSize, options.MlpRatio);
    }

    private static void ValidateFourPositive(int[] values, string parameterName)
    {
        if (values.Length != 4 || values.Any(value => value <= 0))
            throw new ArgumentException("OneFormer requires exactly four positive stage values.", parameterName);
    }

    /// <summary>
    /// The paper configuration (oneformer_swin_large_bs16_160k.yaml, or oneformer_dinat_large_bs16_160k.yaml for
    /// <see cref="OneFormerModelSize.DiNATLarge"/>): Swin-L (window 12) or DiNAT-L, drop path 0.3, the MSDeformAttn pixel
    /// decoder and the 9-layer decoder whose initial queries come from the task token.
    /// </summary>
    internal static Common.Mask2FormerNetworkConfiguration PaperConfiguration(int classes, int queries, int height, int width,
        int channels = 3, double dropPath = 0.3, OneFormerModelSize modelSize = OneFormerModelSize.SwinLarge)
        => new()
        {
            Backbone = modelSize == OneFormerModelSize.DiNATLarge
                ? DiNATBackbone(channels, height, width, GetModelConfig(modelSize).Depths, new[] { 192, 384, 768, 1536 }, new[] { 6, 12, 24, 48 }, dropPath)
                : Common.MultiScaleBackboneConfiguration.Swin(192, new[] { 2, 2, 18, 2 }, new[] { 6, 12, 24, 48 }, 12, height, width, dropPath, channels),
            Classes = classes,
            Queries = queries,
            LearnedQueryFeatures = false,
        };

    /// <summary>OneFormer's <c>D2DiNAT</c> (kernel 11, MLP ratio 2, the ADE20K dilations, no layer scale).</summary>
    private static Common.MultiScaleBackboneConfiguration DiNATBackbone(int channels, int height, int width, int[] depths, int[] widths,
        int[] heads, double dropPath)
        => new()
        {
            Kind = Common.MultiScaleBackboneKind.DiNAT,
            InputChannels = channels,
            ImageHeight = height,
            ImageWidth = width,
            Depths = depths,
            Widths = widths,
            Heads = heads,
            KernelSize = DiNATKernelSize,
            Dilations = DiNATDilations(),
            MlpRatio = DiNATMlpRatio,
            DropPathRate = dropPath,
        };

    private Common.Mask2FormerNetworkConfiguration Configuration()
    {
        var backbone = _options.ModelSize == OneFormerModelSize.DiNATLarge
            ? DiNATBackbone(_channels, _height, _width, _depths, _channelDims, _attentionHeads, _options.DropRate)
            : new Common.MultiScaleBackboneConfiguration
        {
            Kind = Common.MultiScaleBackboneKind.Swin,
            InputChannels = _channels,
            ImageHeight = _height,
            ImageWidth = _width,
            Depths = _depths,
            Widths = _channelDims,
            Heads = _attentionHeads,
            WindowSize = _windowSize,
            PatchSize = _patchSize,
            MlpRatio = _mlpRatio,
            DropPathRate = _options.DropRate,
        };
        return new Common.Mask2FormerNetworkConfiguration
        {
            Backbone = backbone,
            Dim = _decoderDim,
            Classes = _numClasses,
            Queries = _options.NumQueries,
            LearnedQueryFeatures = false,
        };
    }

    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input) => Forward(input, OneFormerTask.Semantic);

    /// <summary>The semantic-inference scores <c>[B, K, H, W]</c> of the queries conditioned on <paramref name="task"/>.</summary>
    internal Tensor<T> Forward(Tensor<T> input, OneFormerTask task)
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
            var predictions = _network.Forward(input, task);
            output = Common.Mask2FormerNetwork<T>.SemanticInference(Engine, predictions[predictions.Count - 1], input.Shape[2], input.Shape[3]);
        }
        if (!hasBatch) output = RemoveBatchDimension(output);
        return output;
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_useNativeMode) return PredictOnnx(input);
        if (input.Rank != 4) input = AddBatchDimension(input);
        return Forward(input);
    }

    /// <inheritdoc />
    /// <remarks>A loss configured after construction replaces the set-prediction objective, as the constructor's does.</remarks>
    private protected override void OnLossFunctionConfigured(ILossFunction<T> lossFunction) => _lossFunction = lossFunction;

    /// <summary>
    /// Trains the semantic task with the Mask2Former set-prediction loss (OneFormer's mask and class losses) when no
    /// loss function was given to the constructor.
    /// </summary>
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

    /// <summary>The set-prediction loss of one training batch on the semantic task.</summary>
    internal Tensor<T> SetPredictionLoss(Tensor<T> input, Tensor<T> expected)
    {
        var network = _network ?? throw new InvalidOperationException("The native network is not initialized.");
        bool hasBatch = input.Rank == 4;
        var batched = hasBatch ? input : AddBatchDimension(input);
        var target = hasBatch ? expected : AddLeadingBatchDimension(expected);
        return Common.Mask2FormerNetwork<T>.SetPredictionLoss(Engine, network.Forward(batched, OneFormerTask.Semantic), target,
            _numClasses, _options.IgnoreIndex, network.Image.TrainingRandom);
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input.Rank != 4) input = AddBatchDimension(input);
        return _network is null ? base.GetNamedLayerActivations(input) : ObservedLayerActivations(input);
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

    // DELIBERATELY NOT the base's AddBatchDimension/RemoveBatchDimension. Those allocate a new
    // tensor and copy into it; OneFormer reshapes through the Engine so the operation stays on the
    // gradient tape, which its ForwardForTraining path depends on.
    private new Tensor<T> AddBatchDimension(Tensor<T> tensor)
        => Engine.Reshape(tensor, [1, tensor.Shape[0], tensor.Shape[1], tensor.Shape[2]]);

    private Tensor<T> AddLeadingBatchDimension(Tensor<T> tensor)
    {
        var shape = new int[tensor.Rank + 1];
        shape[0] = 1;
        for (int i = 0; i < tensor.Rank; i++) shape[i + 1] = tensor.Shape[i];
        return Engine.Reshape(tensor, shape);
    }

    private new Tensor<T> RemoveBatchDimension(Tensor<T> tensor)
    {
        int[] newShape = new int[tensor.Shape.Length - 1];
        for (int i = 0; i < newShape.Length; i++) newShape[i] = tensor.Shape[i + 1];
        return Engine.Reshape(tensor, newShape);
    }

    /// <summary>Builds the Swin-L or DiNAT-L backbone, the MSDeformAttn pixel decoder, the task MLP, the class transformer and the
    /// masked-attention decoder.</summary>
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
        _network = new OneFormerNetwork<T>(Engine, layers, Configuration(),
            _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42), supplied);
        Layers.AddRange(layers);
        _encoderLayerEnd = Layers.Count;
    }

    /// <summary>Registers the pixel decoder's deformable encoder layers, which are parameter modules rather than layers.</summary>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent("oneformer-pixel-decoder-encoder", new DelegatingCvParameterModule<T>(EncoderParameterSources));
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
            _network.Forward(new Tensor<T>(new[] { 1, _channels, _height, _width }), OneFormerTask.Semantic);
        }
        _lazyShapesResolved = true;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "OneFormer" }, { "Description", "OneFormer Universal Segmentation (Task-Conditioned)" },
                { "InputHeight", _height }, { "InputWidth", _width }, { "InputChannels", _channels },
                { "NumClasses", _numClasses }, { "NumQueries", _options.NumQueries },
                { "ModelSize", _options.ModelSize.ToString() }, { "DecoderDim", _decoderDim },
                { "DropRate", _options.DropRate }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc />
    public override PanopticSegmentationResult<T> SegmentPanoptic(Tensor<T> image)
        => SegmentPanopticFromSemanticPrediction(image);
}

/// <summary>The task OneFormer's queries are conditioned on.</summary>
internal enum OneFormerTask
{
    Semantic,
    Instance,
    Panoptic,
}

/// <summary>
/// OneFormer's network (SHI-Labs/OneFormer): the Mask2Former backbone and MSDeformAttn pixel decoder, the task token
/// (<c>task_mlp</c>, a 2-layer MLP over the 77 CLIP-BPE ids of "the task is {task}"), the class transformer (2 DETR
/// decoder layers whose targets are the normalized task token, attending to the sine encoding of the 1/4 grid keyed by the projected mask features) whose
/// <c>N - 1</c> outputs plus the task token are the initial queries, and the 9-layer masked-attention decoder.
/// </summary>
internal sealed class OneFormerNetwork<T>
{
    /// <summary><c>TASK_SEQ_LEN</c>.</summary>
    internal const int TaskLength = 77;

    /// <summary><c>CLASS_DEC_LAYERS</c>.</summary>
    internal const int ClassDecoderLayers = 2;

    private const int ClassLayerCount = 13;

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly DenseLayer<T> _taskHidden;
    private readonly DenseLayer<T> _taskOutput;
    private readonly ConvolutionalLayer<T> _classInputProjection;
    private readonly List<LayerBase<T>> _classLayers = new();
    private readonly LayerNormalizationLayer<T> _classNorm;

    /// <summary>Builds the network on a given backbone (reference tests feed fixed features);
    /// <see cref="Common.Mask2FormerNetworkConfiguration.Backbone"/> is not read.</summary>
    public OneFormerNetwork(IEngine engine, List<LayerBase<T>> layers, Common.Mask2FormerNetworkConfiguration configuration,
        Common.IMultiScaleBackbone<T> backbone)
        : this(engine, layers, configuration, Tensors.Helpers.RandomHelper.CreateSeededRandom(0), backbone)
    {
    }

    public OneFormerNetwork(IEngine engine, List<LayerBase<T>> layers, Common.Mask2FormerNetworkConfiguration configuration, Random random,
        Common.IMultiScaleBackbone<T>? suppliedBackbone = null)
    {
        _constructionEngine = engine;
        Image = new Common.Mask2FormerNetwork<T>(engine, layers, configuration with { LearnedQueryFeatures = false }, random, suppliedBackbone);
        int d = configuration.Dim;
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        IActivationFunction<T> relu = new AiDotNet.ActivationFunctions.ReLUActivation<T>();
        _taskHidden = Own(new DenseLayer<T>(d, relu));
        _taskOutput = Own(new DenseLayer<T>(d));
        _classInputProjection = Own(ConvolutionalLayer<T>.WithInputDepth(d, d, 1));
        for (int l = 0; l < ClassDecoderLayers; l++)
        {
            for (int p = 0; p < 4; p++) _classLayers.Add(Own(new DenseLayer<T>(d)));          // self-attention Q, K, V, O
            _classLayers.Add(Own(new LayerNormalizationLayer<T>(d)));
            for (int p = 0; p < 4; p++) _classLayers.Add(Own(new DenseLayer<T>(d)));          // cross-attention Q, K, V, O
            _classLayers.Add(Own(new LayerNormalizationLayer<T>(d)));
            _classLayers.Add(Own(new DenseLayer<T>(configuration.FeedForward, relu)));
            _classLayers.Add(Own(new DenseLayer<T>(d)));
            _classLayers.Add(Own(new LayerNormalizationLayer<T>(d)));
        }
        _classNorm = Own(new LayerNormalizationLayer<T>(d));
    }

    public Common.Mask2FormerNetwork<T> Image { get; }

    /// <summary>
    /// OneFormer's parameter count: the Mask2Former network without the learned query table, plus the task MLP, the class
    /// input projection and the class transformer.
    /// </summary>
    internal static long ParameterCount(Common.Mask2FormerNetworkConfiguration configuration)
    {
        var c = configuration with { LearnedQueryFeatures = false };
        long d = c.Dim, f = c.FeedForward;
        long classLayer = 8 * (d * d + d) + 3 * (2 * d) + (d * f + f) + (f * d + d);
        return c.ParameterCount() + (TaskLength * d + d) + (d * d + d) + (d * d + d) + ClassDecoderLayers * classLayer + 2 * d;
    }

    /// <summary>The 77 CLIP-BPE ids of "the task is {task}" (start, text, end, zero padding), as OneFormer's tokenizer gives.</summary>
    internal static double[] TaskTokens(OneFormerTask task)
    {
        int[] ids = task switch
        {
            OneFormerTask.Instance => new[] { 49406, 518, 10549, 533, 34572, 49407 },
            OneFormerTask.Panoptic => new[] { 49406, 518, 10549, 533, 1072, 24755, 49407 },
            _ => new[] { 49406, 518, 10549, 533, 29119, 1550, 49407 },
        };
        var tokens = new double[TaskLength];
        for (int i = 0; i < ids.Length; i++) tokens[i] = ids[i];
        return tokens;
    }

    public IReadOnlyList<Common.Mask2FormerPrediction<T>> Forward(Tensor<T> image, OneFormerTask task)
    {
        var (maskFeatures, levels) = Image.Encode(image);
        int b = maskFeatures.Shape[0], d = maskFeatures.Shape[1], h = maskFeatures.Shape[2], w = maskFeatures.Shape[3], hw = h * w;
        var spec = Image.Spec;
        int n = spec.Queries, heads = spec.Heads;

        var tokens = new Tensor<double>(new[] { 1, TaskLength }, new Vector<double>(TaskTokens(task))).Cast<T>();
        var taskToken = _taskOutput.Forward(_taskHidden.Forward(_engine.TensorBroadcastTo(tokens, new[] { b, TaskLength }))); // [B, D]
        taskToken = Common.KMaXTransformerDecoder.Rows(Image.DecoderLayers[spec.NormIndex],
            _engine.Reshape(taskToken, new[] { b, 1, d }));                                       // use_task_norm: decoder_norm

        var identity = _engine.TensorOneHot<T>(_engine.TensorArange<int>(0, n, 1), n);
        var queryEmbed = Image.DecoderLayers[spec.QueryEmbedIndex].Forward(identity);             // [N, D]
        var queryPosition = _engine.TensorBroadcastTo(_engine.Reshape(
            _engine.TensorSlice(queryEmbed, new[] { 0, 0 }, new[] { n - 1, d }), new[] { 1, n - 1, d }), new[] { b, n - 1, d });

        // The class transformer's memory is the sine encoding of the 1/4 grid and its keys add the projected mask features:
        // the reference calls class_transformer(src = pe_layer(mask_features), pos_embed = class_input_proj(mask_features)),
        // and the DETR decoder layer attends with key = src + pos, value = src.
        var memory = _engine.TensorBroadcastTo(_engine.Reshape(
            Common.Mask2FormerTransformerDecoder.SinePositionEmbedding<T>(d, h, w), new[] { 1, hw, d }), new[] { b, hw, d });
        var memoryKey = _engine.TensorAdd(memory,
            _engine.TensorPermute(_engine.Reshape(_classInputProjection.Forward(maskFeatures), new[] { b, d, hw }), new[] { 0, 2, 1 }));
        var target = _engine.TensorBroadcastTo(taskToken, new[] { b, n - 1, d });
        for (int l = 0; l < ClassDecoderLayers; l++)
        {
            int s = l * ClassLayerCount;
            Tensor<T> R(int i, Tensor<T> x) => Common.KMaXTransformerDecoder.Rows(_classLayers[s + i], x);
            var positioned = _engine.TensorAdd(target, queryPosition);
            var self = Common.Mask2FormerTransformerDecoder.Attend(R(0, positioned), R(1, positioned), R(2, target), heads, null);
            target = R(4, _engine.TensorAdd(target, R(3, self)));
            var cross = Common.Mask2FormerTransformerDecoder.Attend(R(5, _engine.TensorAdd(target, queryPosition)), R(6, memoryKey), R(7, memory), heads, null);
            target = R(9, _engine.TensorAdd(target, R(8, cross)));
            target = R(12, _engine.TensorAdd(target, R(11, R(10, target))));
        }
        target = Common.KMaXTransformerDecoder.Rows(_classNorm, target);

        var queries = _engine.TensorConcatenate(new[] { target, taskToken }, 1);                   // [B, N, D]
        return Image.Decode(maskFeatures, levels, queries);
    }
}
