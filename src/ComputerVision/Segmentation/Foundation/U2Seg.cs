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
/// U2Seg: Unified Unsupervised Segmentation framework.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> U2Seg performs instance, semantic, and panoptic segmentation without
/// requiring any human annotations. Instead of being trained on thousands of manually-labeled images,
/// U2Seg discovers object boundaries and categories through unsupervised learning — making it ideal
/// for domains where annotation is expensive or unavailable.
///
/// Common use cases:
/// - Segmentation where manual annotation is too expensive or time-consuming
/// - Domain adaptation (applying segmentation to new, unlabeled domains)
/// - Research in self-supervised and unsupervised vision
/// - Bootstrap labeling for subsequent supervised training
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Unsupervised approach: discovers segments via self-supervised features (DINO/DINOv2)
/// - Uses a Mask2Former-like architecture but trained with pseudo-labels
/// - Handles instance, semantic, and panoptic segmentation without annotations
/// - Fixed architecture based on Swin-T backbone
/// </para>
/// <para>
/// <b>Reference:</b> Niu et al., "Unsupervised Universal Image Segmentation", CVPR 2024.
/// </para>
/// <para>
/// <b>Architecture:</b> the native model builds the official u2seg/U2Seg network (configs/COCO-PanopticSegmentation/
/// u2seg_R50_800.yaml on detectron2's Base-Panoptic-FPN): a ResNet-50 (DINO-initialized in the paper), an FPN with
/// BatchNorm (256 wide), Panoptic FPN's semantic head (128-wide 3x3 convolution, GroupNorm and ReLU towers to stride 4,
/// summed, 1x1 predictor; 28 classes = 27 stuff clusters + things) and the Cascade Mask R-CNN instance branch
/// (<c>CascadeROIHeads</c>, class-agnostic boxes, 800 cluster classes), the library's <c>CascadeMaskRCNNHead</c>. It is
/// NOT a Mask2Former. The prediction is the semantic head's logits at the input size. <c>SegmentPanoptic</c> runs the FPN
/// once and combines the cascade head's detections and masks (things) with the semantic map (stuff; semantic class 0 is
/// the "things" class of detectron2's separated panoptic annotations), as detectron2's
/// <c>combine_semantic_and_instance_outputs</c> does (overlap 0.5, stuff area 4096, instance score 0.5). Train adds the
/// cascade's RPN, three stage and mask losses to the semantic loss (weighted 0.5, Base-Panoptic-FPN) when the target
/// carries instances: <c>[NumClasses + 2, H, W]</c>, the semantic one-hot planes followed by a per-pixel instance id
/// plane (0 = none) and a per-pixel instance class plane (in <c>[0, 800)</c>). A <c>[NumClasses, H, W]</c> target, or a
/// configuration without the instance branch, trains the semantic head alone. The RPN scores each anchor with one
/// sigmoid logit (binary cross-entropy), as detectron2's <c>StandardRPNHead</c>.
/// </para>
/// <para>Native U2Seg checkpoints must include the registered cascade state, empty for a semantic-only model.
/// Compatible layouts load in place. Use the original release to open older checkpoints whose
/// weights cannot be mapped to this graph. Loading such a checkpoint throws <see cref="System.IO.InvalidDataException"/>.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a U2Seg model for unsupervised universal segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.ImageSegmentation,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 150);
/// var model = new U2Seg&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new U2Seg&lt;double&gt;(architecture,
///     options: new U2SegOptions { NumClasses = 150 });
///
/// // Or load a pre-trained ONNX model for annotation-free segmentation
/// var onnxModel = new U2Seg&lt;double&gt;(architecture, "u2seg.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Unsupervised Universal Image Segmentation", "https://arxiv.org/abs/2312.17243", Year = 2024, Authors = "Dantong Niu, Xudong Wang, Xinyang Han, Long Lian, Roei Herzig, Trevor Darrell")]
public partial class U2Seg<T> : Common.PanopticSegmentationBase<T>, IPredictionTargetProjection<T>
{
    private readonly U2SegOptions _options;
    private U2SegNetwork<T>? _network;
    private protected override bool RequiresComponentCheckpoint => _network is not null;
    private protected override bool RequiresInPlaceLayerRestore => _network is not null;
    [AiDotNet.Attributes.Scratch]
    private bool _resolvingShapes;
    private bool _lazyShapesResolved;
    [AiDotNet.Attributes.Scratch]
    private Random? _trainingRandom;

    // detectron2 MODEL.PANOPTIC_FPN.COMBINE (u2seg_R50_800.yaml and Base-Panoptic-FPN.yaml keep the defaults) and
    // Base-Panoptic-FPN.yaml's SEM_SEG_HEAD.LOSS_WEIGHT (PANOPTIC_FPN.INSTANCE_LOSS_WEIGHT stays 1).
    private const double CombineOverlapThreshold = 0.5;
    private const double CombineStuffAreaLimit = 4096;
    private const double CombineInstanceScoreThreshold = 0.5;
    private const double SemanticLossWeight = 0.5;

    internal bool UseNativeMode => _useNativeMode;

    /// <summary>The native network, or null for custom layers or ONNX.</summary>
    internal U2SegNetwork<T>? Network => _network;

    /// <summary>
    /// Initializes U2Seg in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function for the semantic head (default: cross-entropy).</param>
    /// <param name="options">Optional model options.</param>
    public U2Seg(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        U2SegOptions? options = null)
        : base(architecture, optimizer, lossFunction, (options ??= new U2SegOptions()).NumClasses,
               options.NumClasses - ThingClassCount, ThingClassCount)
    {
        options.Validate();
        _options = options;
        Options = _options;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes U2Seg in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public U2Seg(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        U2SegOptions? options = null)
        : base(architecture, onnxModelPath, (options ??= new U2SegOptions()).NumClasses,
               options.NumClasses - ThingClassCount, ThingClassCount)
    {
        options.Validate();
        _options = options;
        Options = _options;
        InitializeLayers();
    }

    // The semantic head's class 0 is "things"; the classes after it are the stuff clusters. An instance's cluster id
    // comes from the cascade head, not from the semantic taxonomy these counts describe.
    private const int ThingClassCount = 1;

    /// <summary>The paper configuration: R50, FPN 256, semantic head 128 wide, 800 instance clusters.</summary>
    internal static U2SegConfiguration PaperConfiguration(int semanticClasses, int channels = 3) => new()
    {
        // CutLER/U2Seg configurations train the backbone with SyncBN, not FrozenBN.
        Backbone = Common.MultiScaleBackboneConfiguration.ResNet(new[] { 3, 4, 6, 3 }, channels) with { FrozenBatchNorm = false },
        SemanticClasses = semanticClasses,
    };

    private U2SegConfiguration Configuration()
        => _options.ArchitectureOverride is { } custom
            ? custom with { SemanticClasses = _numClasses }
            : PaperConfiguration(_numClasses, _channels) with { InstanceClasses = _options.NumInstanceClasses };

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
            output = _network.SemanticLogits(input);
        }
        if (!hasBatch) output = RemoveBatchDimension(output);
        return output;
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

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

    /// <summary>Builds the ResNet-50, the FPN, the Panoptic FPN semantic head and the Cascade Mask R-CNN branch.</summary>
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

        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.ResetForModelConstruction(_options.Seed);
        var layers = new List<LayerBase<T>>();
        _network = new U2SegNetwork<T>(Engine, layers, Configuration(),
            Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42), supplied);
        Layers.AddRange(layers);
        _encoderLayerEnd = Layers.Count;
    }

    /// <summary>Registers the Cascade Mask R-CNN branch, a parameter module rather than layers.</summary>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent("u2seg-cascade-mask-rcnn", new DelegatingCvParameterModule<T>(InstanceParameterSources));
    }

    private IEnumerable<AiDotNet.Interfaces.IParameterSource<T>?> InstanceParameterSources()
    {
        if (_network?.InstanceHead is { } head) yield return head;
    }

    /// <summary>Resolves the lazy layers through one real forward: the network is not a sequential layer chain.</summary>
    protected override void ResolveLazyLayerShapes()
    {
        if (_lazyShapesResolved || _resolvingShapes) return;
        if (_network is null) { base.ResolveLazyLayerShapes(); return; }
        _resolvingShapes = true;
        try
        {
            using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
            // RunInEvaluationMode also enters InferenceMode and restores the prior training mode.
            RunInEvaluationMode(() => _network.SemanticLogits(new Tensor<T>(new[] { 1, _channels, _height, _width })));
            _lazyShapesResolved = true;
        }
        finally
        {
            _resolvingShapes = false;
        }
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
                { "ModelName", "U2Seg" }, { "InputHeight", _height }, { "InputWidth", _width },
                { "InputChannels", _channels }, { "NumClasses", _numClasses },
                { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count },
                { "ModelType", "U2Seg" }, { "ParameterCount", GetParameterCount() },
                { "Architecture", !_useNativeMode ? "ONNX" : _network is null ? "Custom" :
                    _network.InstanceHead is null ? "Panoptic FPN" : "Panoptic FPN with Cascade Mask R-CNN" },
                { "InputShape", new[] { _channels, _height, _width } },
                { "OutputShape", new[] { _numClasses, _height, _width } },
                { "InstanceClasses", _network?.Configuration.InstanceClasses ?? 0 }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>
    private protected override bool LearningRuleTakesStep(Tensor<T> input, Tensor<T> target)
        => _network?.InstanceHead is not null && _useNativeMode && input is not null && target is not null
            && target.Rank is 3 or 4 && target.Shape[target.Rank - 3] == _numClasses + 2;

    /// <summary>
    /// Trains Panoptic FPN's joint objective when the target carries instances (see the class remarks): 0.5 times the
    /// semantic loss plus, per image, the cascade head's RPN, stage and mask losses (averaged over the batch).
    /// </summary>
    private protected override bool TryApplyInternalLearningRule(Tensor<T> input, Tensor<T> target)
    {
        if (!LearningRuleTakesStep(input, target)) return false;
        var batched = input.Rank == 4 ? input : AddBatchDimension(input);
        var batchedTarget = target.Rank == 4 ? target : AddBatchDimension(target);
        // The step's own optimizer: one a caller drives the step with, or one configured on the network, outranks the model's.
        TrainWithCustomObjective(batched, batchedTarget, PanopticLoss, ActiveStepOptimizer ?? Optimizer);
        return true;
    }

    /// <inheritdoc />
    /// <remarks>
    /// The panoptic objective cannot be split over the parts of an accumulated step: the FPN's lateral and output
    /// convolutions are each followed by a BatchNorm (as are the ResNet's, which train unfrozen by default), so a training forward
    /// normalizes every image with the mean and variance of the whole batch; one image's loss, and its gradient, depend
    /// on every other image's activations, which a part does not have. Refused before the step updates anything.
    /// </remarks>
    private protected override Func<int, Tensor<T>>? AccumulatedObjective(IReadOnlyList<(Tensor<T> Input, Tensor<T> Target)> parts)
    {
        if (!parts.Any(part => LearningRuleTakesStep(part.Input, part.Target))) return null;
        throw new NotSupportedException(
            "U2Seg cannot train its panoptic objective with gradient accumulation: its FPN's BatchNorm layers normalize a "
            + "training forward with the statistics of the whole batch, so the "
            + "loss of one part of the batch depends on the images of the other parts. Train the batch in one step.");
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Without the instance head the model trains its semantic branch alone (see the class remarks), so a batched
    /// panoptic target <c>[N, K + 2, H, W]</c> is narrowed to its K semantic planes, the ones the K class logits are
    /// scored against. A model with the instance head reads the whole target, and any other target is unchanged.
    /// </remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
    {
        var (preparedInput, preparedTarget) = base.PrepareTrainingPair(input, target, draw);
        if (_network?.InstanceHead is null && preparedTarget is not null && preparedTarget.Rank == 4
            && preparedTarget.Shape[1] == _numClasses + 2)
            preparedTarget = Engine.TensorNarrow(preparedTarget, 1, 0, _numClasses);
        return (preparedInput, preparedTarget);
    }

    /// <summary>
    /// A panoptic target's semantic planes (the first K of K + 2), which <c>Predict</c>'s K class planes are scored
    /// against; any other target unchanged. Training still reads the whole target.
    /// </summary>
    Tensor<T> IPredictionTargetProjection<T>.PredictionTarget(Tensor<T> target)
    {
        if (target is null) throw new ArgumentNullException(nameof(target));
        return (target.Rank == 3 || target.Rank == 4) && target.Shape[target.Rank - 3] == _numClasses + 2
            ? Engine.TensorNarrow(target, target.Rank - 3, 0, _numClasses)
            : target;
    }

    /// <summary>The joint semantic and cascade loss of one batch, recomputed from the input.</summary>
    internal Tensor<T> PanopticLoss(Tensor<T> input, Tensor<T> target)
    {
        var network = _network ?? throw new InvalidOperationException("The native network is not initialized.");
        var head = network.InstanceHead ?? throw new InvalidOperationException("The configuration has no instance branch.");
        int b = input.Shape[0], h = input.Shape[2], w = input.Shape[3], k = _numClasses;
        if (target.Rank != 4 || target.Shape[0] != b || target.Shape[1] != k + 2 || target.Shape[2] != h || target.Shape[3] != w)
            throw new ArgumentException($"The panoptic target must be [{b}, {k + 2}, {h}, {w}].", nameof(target));
        var random = _trainingRandom ??= _options.Seed is int seed
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();

        var fpn = network.Fpn(input);
        var semantic = LossFunction.ComputeTapeLoss(network.SemanticLogits(fpn, h, w), Engine.TensorNarrow(target, 1, 0, k));
        var loss = Engine.TensorMultiplyScalar(Engine.Reshape(semantic, new[] { 1 }), NumOps.FromDouble(SemanticLossWeight));
        for (int i = 0; i < b; i++)
        {
            var levels = fpn.Select(level => Engine.TensorNarrow(level, 0, i, 1)).ToList();
            var image = Engine.TensorNarrow(target, 0, i, 1);
            var (gold, goldClasses, goldMasks) = Panoptic.CascadeMaskRCNNHead<T>.TargetsFromInstanceIds(
                Engine.Reshape(Engine.TensorNarrow(image, 1, k, 1), new[] { h, w }),
                Engine.Reshape(Engine.TensorNarrow(image, 1, k + 1, 1), new[] { h, w }),
                network.Configuration.InstanceClasses);
            var instance = head.Loss(levels, h, w, gold, goldClasses, goldMasks, random);
            loss = Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(Engine.Reshape(instance, new[] { 1 }), NumOps.FromDouble(1.0 / b)));
        }

        return loss;
    }

    /// <inheritdoc />
    /// <remarks>
    /// With the instance branch, Panoptic FPN's inference: one FPN pass feeds the semantic head (logits resized to the
    /// image, arg-max) and the Cascade Mask R-CNN head (cascade-averaged scores, NMS 0.5, at most 100 detections, masks
    /// pasted at 0.5); detections are pasted by descending score while it reaches 0.5 and at most half of the mask is
    /// already claimed, then every stuff class (semantic classes 1 and up) whose unclaimed area reaches 4096 pixels
    /// becomes one segment. Thing segments carry the instance cluster id, stuff segments the semantic class. Without
    /// the branch (or in ONNX mode) the semantic map's thing class (class 0) is split into connected components.
    /// </remarks>
    public override PanopticSegmentationResult<T> SegmentPanoptic(Tensor<T> image)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        var network = _network;
        if (network?.InstanceHead is not { } head || !_useNativeMode) return SegmentPanopticFromSemanticPrediction(image, thingsFirst: true);
        var batched = image.Rank == 4 ? image : AddBatchDimension(image);
        if (batched.Rank != 4 || batched.Shape[0] != 1) throw new ArgumentException("SegmentPanoptic takes one image.", nameof(image));
        int h = batched.Shape[2], w = batched.Shape[3];
        var (logits, detections) = RunInEvaluationMode(() =>
        {
            var fpn = network.Fpn(batched);
            return (network.SemanticLogits(fpn, h, w), head.Detect(fpn, h, w));
        });

        return CombinePanoptic(logits, detections.Masks, detections.Classes, detections.Scores);
    }

    /// <summary>
    /// detectron2's <c>combine_semantic_and_instance_outputs</c> over semantic logits <c>[1, K, H, W]</c> and instance
    /// masks <c>[M, H*W]</c>, classes and scores; semantic class 0 is the "things" class and never becomes a stuff segment.
    /// </summary>
    internal PanopticSegmentationResult<T> CombinePanoptic(Tensor<T> semanticLogits, Tensor<int> instanceMasks, int[] instanceClasses, Tensor<T> instanceScores)
    {
        int k = semanticLogits.Shape[1], h = semanticLogits.Shape[2], w = semanticLogits.Shape[3];
        var probabilities = Engine.Reshape(Engine.TensorSoftmax(semanticLogits, 1), new[] { k, h * w });
        var semantic = Engine.TensorArgMax(probabilities, 0);
        var isThing = new bool[k];
        isThing[0] = true;
        return Common.MaskClassificationOps.MergePanopticFpn(semantic, probabilities, instanceMasks, instanceClasses,
            instanceScores, isThing, h, w,
            new Common.PanopticFpnSettings(CombineInstanceScoreThreshold, CombineOverlapThreshold, CombineStuffAreaLimit), 1.0);
    }
}

/// <summary>The widths of U2Seg's Panoptic Cascade Mask R-CNN (detectron2 Base-Panoptic-FPN defaults).</summary>
internal sealed record U2SegConfiguration
{
    public Common.MultiScaleBackboneConfiguration Backbone { get; init; } = Common.MultiScaleBackboneConfiguration.ResNet(new[] { 3, 4, 6, 3 }) with { FrozenBatchNorm = false };

    /// <summary><c>FPN.OUT_CHANNELS</c> (256; the cascade head reads 256-channel levels).</summary>
    public int FpnDim { get; init; } = 256;

    /// <summary><c>SEM_SEG_HEAD.CONVS_DIM</c> (128).</summary>
    public int SemanticDim { get; init; } = 128;

    /// <summary><c>SEM_SEG_HEAD.NUM_CLASSES</c> (28: 27 stuff clusters and one thing class).</summary>
    public int SemanticClasses { get; init; } = 28;

    /// <summary><c>ROI_HEADS.NUM_CLASSES</c> (800 instance clusters); 0 leaves the instance branch out.</summary>
    public int InstanceClasses { get; init; } = 800;

    /// <summary>GroupNorm groups of the semantic head (32).</summary>
    public int Groups { get; init; } = 32;

    /// <summary>Backbone, FPN and semantic head (the instance branch is counted by <see cref="InstanceParameterCount"/>).</summary>
    public long DenseParameterCount()
    {
        long f = FpnDim, c = SemanticDim;
        var ch = Backbone.Channels;
        long total = Backbone.ParameterCount();
        for (int i = 0; i < 4; i++) total += ch[i] * f + 2 * f + 9 * f * f + 2 * f;    // lateral + BN, output + BN (bias-free)
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < Math.Max(1, i); k++) total += 9 * (k == 0 ? f : c) * c + 2 * c; // conv + GroupNorm
        return total + c * SemanticClasses + SemanticClasses;
    }

    /// <summary>The BatchNorm running statistics of the backbone and the FPN's eight BatchNorms (in the library layers'
    /// parameter vector; buffers in PyTorch).</summary>
    public long BatchNormStatistics() => Backbone.BatchNormStatistics() + 2L * 8 * FpnDim;

    /// <summary>
    /// The Cascade Mask R-CNN branch: the RPN (3x3 conv, one objectness logit and 4 deltas for each of 3 anchors), three cascade
    /// stages (two 1024 FCs over 7x7x256 RoIs, <c>K + 1</c> classes, class-agnostic deltas) and the mask head (four 3x3
    /// convs, a 2x2 deconvolution, a per-class 1x1 predictor).
    /// </summary>
    public long InstanceParameterCount()
    {
        if (InstanceClasses == 0) return 0;
        long f = FpnDim, k = InstanceClasses;
        long rpn = 9 * f * f + f + f * 3 + 3 + f * 12 + 12;
        long stage = 49 * f * 1024 + 1024 + 1024L * 1024 + 1024 + 1024 * (k + 1) + (k + 1) + 1024 * 4 + 4;
        long mask = 4 * (9 * f * 256 + 256) + (256L * 256 * 4 + 256) + 256 * k + k;
        return rpn + 3 * stage + mask;
    }
}

/// <summary>
/// U2Seg's network: ResNet trunk, FPN (bias-free 1x1 lateral and 3x3 output convolutions, each with BatchNorm;
/// nearest top-down), Panoptic FPN's <c>SemSegFPNHead</c> and the Cascade Mask R-CNN branch on P2-P5.
/// </summary>
internal sealed class U2SegNetwork<T>
{
    private readonly IEngine _engine;
    private readonly List<(ConvolutionalLayer<T> Conv, BatchNormalizationLayer<T> Norm)> _lateral = new();
    private readonly List<(ConvolutionalLayer<T> Conv, BatchNormalizationLayer<T> Norm)> _output = new();
    private readonly List<List<(ConvolutionalLayer<T> Conv, GroupNormalizationLayer<T> Norm)>> _semantic = new();
    private readonly ConvolutionalLayer<T> _predictor;

    // The FPN width the library's cascade head is built for (detectron2's FPN.OUT_CHANNELS).
    private const int CascadeWidth = 256;

    public U2SegNetwork(IEngine engine, List<LayerBase<T>> layers, U2SegConfiguration configuration, Random random,
        Common.IMultiScaleBackbone<T>? suppliedBackbone = null)
    {
        _engine = engine;
        Configuration = configuration;
        Backbone = suppliedBackbone ?? Common.MultiScaleBackbones.Create(engine, layers, configuration.Backbone, random);
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        int f = configuration.FpnDim, c = configuration.SemanticDim;
        for (int i = 0; i < 4; i++)
        {
            _lateral.Add((Own(ConvolutionalLayer<T>.WithInputDepth(Backbone.Channels[i], f, 1, biasMode: Enums.BiasMode.Never)),
                Own(new BatchNormalizationLayer<T>(f, 1e-5, 0.9))));
            _output.Add((Own(ConvolutionalLayer<T>.WithInputDepth(f, f, 3, 1, 1, biasMode: Enums.BiasMode.Never)),
                Own(new BatchNormalizationLayer<T>(f, 1e-5, 0.9))));
        }
        for (int i = 0; i < 4; i++)
        {
            var tower = new List<(ConvolutionalLayer<T>, GroupNormalizationLayer<T>)>();
            for (int k = 0; k < Math.Max(1, i); k++)
                tower.Add((Own(ConvolutionalLayer<T>.WithInputDepth(k == 0 ? f : c, c, 3, 1, 1, biasMode: Enums.BiasMode.Never)),
                    Own(new GroupNormalizationLayer<T>(Math.Min(configuration.Groups, c), c, 1e-5))));
            _semantic.Add(tower);
        }
        _predictor = Own(ConvolutionalLayer<T>.WithInputDepth(c, configuration.SemanticClasses, 1));
        if (configuration.InstanceClasses > 0)
        {
            if (f != CascadeWidth)
                throw new ArgumentException("The cascade head reads 256-channel FPN levels.", nameof(configuration));
            InstanceHead = new Panoptic.CascadeMaskRCNNHead<T>(configuration.InstanceClasses);
        }
    }

    public U2SegConfiguration Configuration { get; }

    public Common.IMultiScaleBackbone<T> Backbone { get; }

    /// <summary>The Cascade Mask R-CNN branch (null when the configuration leaves it out).</summary>
    public Panoptic.CascadeMaskRCNNHead<T>? InstanceHead { get; }

    /// <summary>The FPN levels P2-P5, finest first.</summary>
    public List<Tensor<T>> Fpn(Tensor<T> image)
    {
        var stages = Backbone.Forward(image);
        return Common.FeaturePyramidOps.TopDown<T>(stages,
            _lateral.Select(m => (Func<Tensor<T>, Tensor<T>>)(x => m.Norm.Forward(m.Conv.Forward(x)))).ToList(),
            _output.Select(m => (Func<Tensor<T>, Tensor<T>>)(x => m.Norm.Forward(m.Conv.Forward(x)))).ToList());
    }

    /// <summary>The semantic head's logits <c>[B, K, H, W]</c> at the image size.</summary>
    public Tensor<T> SemanticLogits(Tensor<T> image) => SemanticLogits(Fpn(image), image.Shape[2], image.Shape[3]);

    /// <summary>The semantic head's logits <c>[B, K, height, width]</c> from the FPN levels P2-P5.</summary>
    public Tensor<T> SemanticLogits(IReadOnlyList<Tensor<T>> fpn, int height, int width)
    {
        Tensor<T>? sum = null;
        for (int i = 0; i < 4; i++)
        {
            var x = fpn[i];
            foreach (var (conv, norm) in _semantic[i])
            {
                x = _engine.ReLU(norm.Forward(conv.Forward(x)));
                if (i > 0) x = SpatialResampling.Resize(_engine, x, x.Shape[2] * 2, x.Shape[3] * 2);
            }
            if (sum is not null && (x.Shape[2] != sum.Shape[2] || x.Shape[3] != sum.Shape[3]))
                x = SpatialResampling.Resize(_engine, x, sum.Shape[2], sum.Shape[3]);
            sum = sum is null ? x : _engine.TensorAdd(sum, x);
        }
        return SpatialResampling.Resize(_engine, _predictor.Forward(sum ?? throw new InvalidOperationException("No FPN level.")), height, width);
    }
}
