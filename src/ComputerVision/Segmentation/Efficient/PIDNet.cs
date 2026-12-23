using System.IO;
using AiDotNet.Attributes;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Efficient;

/// <summary>
/// PIDNet: A Real-time Semantic Segmentation Network Inspired by PID Controllers.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Real-time semantic segmentation for autonomous driving. Cityscapes and urban scene parsing.
///
/// Common use cases:
/// - Real-time semantic segmentation for autonomous driving
/// - Cityscapes and urban scene parsing
/// - Edge-device semantic segmentation
/// - Balanced speed-accuracy segmentation
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - PID-controller-inspired three-branch architecture (P, I, D)
/// - P-branch: detail features, I-branch: context, D-branch: boundary
/// - Bag of Tricks for efficient feature fusion
/// - Achieves Cityscapes mIoU 80+ at 90+ FPS
/// </para>
/// <para>
/// <b>Reference:</b> Xu et al., "PIDNet: A Real-time Semantic Segmentation Network Inspired by PID Controllers", CVPR 2023.
/// </para>
/// <para>
/// <b>Architecture:</b> the official network (XuJiacong/PIDNet, models/pidnet.py and models/model_utils.py), built by
/// <c>PIDNetNetwork</c>: the I branch (a two-convolution stem to 1/4, basic-block stages to 1/32, a bottleneck stage to
/// 1/64 and pyramid pooling), the P branch (basic blocks at 1/8 fused with the I branch's context by two
/// pixel-attention-guided fusions, Pag), the D branch (boundary detail at 1/8 fed by the I branch's differences), the
/// boundary-attention-guided fusion of the three (Light-Bag for S and M, Bag for L; PAPPM for S and M, DAPPM for L) and
/// the class head, plus the P-branch and boundary heads used in training. <see cref="PIDNetModelSize"/> selects the
/// official PIDNet-S, -M or -L widths; PIDNet-S is the default. The network predicts at 1/8 of the image and
/// <see cref="Common.SegmentationModelBase{T}.Predict"/> resizes the logits to the image, as the reference's inference does.
/// </para>
/// <para>
/// <b>Training:</b> without a loss passed to the constructor, a step minimizes the official objective (FullModel and
/// utils/criterion.py with the Cityscapes configurations): 0.4 times the P head's cross-entropy, the main head's OHEM
/// cross-entropy (threshold 0.9, at least 131072 pixels kept), 20 times the class-balanced boundary BCE, and the OHEM
/// cross-entropy over the pixels the boundary head places on a boundary with probability above 0.8. The default
/// optimizer is the paper's SGD (momentum 0.9, learning rate 0.01, weight decay 5e-4, poly decay 0.9).
/// </para>
/// <para>
/// <b>Parameters:</b> the official code builds 7.63M (S), 28.54M (M) and 36.94M (L) parameters without the training heads
/// for 19 classes, which this network reproduces exactly; the paper reports 7.6M, 34.4M and 36.9M, so PIDNet-M's published
/// figure does not match the released code.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var trainingMasks = Tensor&lt;double&gt;.CreateRandom(1, 3, 32, 32);
/// var inputImage = Tensor&lt;double&gt;.CreateRandom(1, 3, 32, 32);
/// var trainingImages = Tensor&lt;double&gt;.CreateRandom(4, 3, 32, 32);
/// // Use AiModelBuilder facade for real-time semantic segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 1024, inputDepth: 3, outputSize: 19);
///
/// var builder = new AiModelBuilder&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;()
///     .ConfigureModel(new PIDNet&lt;double&gt;(architecture));
///
/// var result = builder.Build(trainingImages, trainingMasks);
/// var segmentation = result.Predict(inputImage);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("PIDNet: A Real-time Semantic Segmentation Network Inspired by PID Controllers", "https://arxiv.org/abs/2206.02066", Year = 2023, Authors = "Jiacong Xu, Zixiang Xiong, Shankar P. Bhattacharyya")]
[PaperOptimizer(OptimizerKind.SgdMomentum, LearningRate = 1e-2, Momentum = 0.9, WeightDecay = 5e-4,
                Schedule = LearningRateSchedulerType.Polynomial, DecayRate = 0.9, MinLearningRate = 0,
                Source = "Xu et al. 2023, Sec. 4.1 and configs/cityscapes/pidnet_*_cityscapes.yaml: SGD with momentum 0.9, initial learning rate 0.01, weight decay 5e-4 and the poly schedule with power 0.9.")]
public partial class PIDNet<T> : Common.SemanticSegmentationBase<T>
{
    private readonly PIDNetOptions _options;

    #region Fields
    // Only PIDNet's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from SemanticSegmentationBase -> SegmentationModelBase.
    private readonly PIDNetModelSize _modelSize;
    // True when a multiclass model got no loss at construction: a step then minimizes the paper's objective. A binary
    // model (one class) keeps the base's binary cross-entropy, whose standard step has a learning signal.
    private readonly bool _paperObjective;
    // The loss in place after construction. A loss configured later (SetLossFunction) replaces it and takes the standard step.
    private readonly ILossFunction<T>? _constructedLoss;
    private PIDNetNetwork<T>? _network;
    #endregion

    #region Properties
    /// <summary>
    /// Gets whether using native mode (trainable) or ONNX mode (inference only).
    /// </summary>
    internal bool UseNativeMode => _useNativeMode;
    internal PIDNetModelSize ModelSize => _modelSize;

    internal PIDNetNetwork<T> Network
        => _network ?? throw new InvalidOperationException("The native network is not initialized (ONNX mode has none).");
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes PIDNet in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: the paper's SGD with momentum).</param>
    /// <param name="lossFunction">Loss function on the main head's logits; by default a step minimizes the paper's
    /// objective over all three heads.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable PIDNet model.
    /// </para>
    /// </remarks>
    public PIDNet(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        PIDNetOptions? options = null)
        : base(architecture, optimizer, Common.IgnoreIndexMaskedLoss<T>.Apply(lossFunction, (options ??= new PIDNetOptions()).IgnoreIndex, 2),
            ValidatedClasses(options))
    {
        _options = options; Options = _options;
        _paperObjective = lossFunction is null && _numClasses > 1;
        _constructedLoss = LossFunction;
        ApplyCityscapesDefaultGeometry(architecture);
        _modelSize = _options.ModelSize;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes PIDNet in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained PIDNet from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public PIDNet(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        PIDNetOptions? options = null)
        : base(architecture, onnxModelPath, ValidatedClasses(options ??= new PIDNetOptions()))
    {
        _options = options; Options = _options;
        ApplyCityscapesDefaultGeometry(architecture);
        _modelSize = _options.ModelSize;
        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options fail before anything is built.
    private static int ValidatedClasses(PIDNetOptions options)
    {
        options.Validate();
        return options.NumClasses;
    }

    /// <summary>
    /// Restores PIDNet's own 1024x2048 fallback for unspecified input geometry.
    /// </summary>
    /// <remarks>
    /// SegmentationModelBase falls back to a square 512x512 when the architecture leaves the input
    /// size unset; PIDNet is a real-time driving model and has always fallen back to Cityscapes'
    /// 1024x2048 frame instead, so that stays the model's own rule.
    /// </remarks>
    private void ApplyCityscapesDefaultGeometry(NeuralNetworkArchitecture<T> architecture)
    {
        if (architecture.InputHeight <= 0) _height = 1024;
        if (architecture.InputWidth <= 0) _width = 2048;
    }
    #endregion

    #region Private Methods
    /// <inheritdoc />
    /// <remarks>The main head's class logits at 1/8 of the image; <c>Predict</c> resizes them to the image.</remarks>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4; if (!hasBatch) input = AddBatchDimension(input);
        var logits = Network.Forward(input, withAuxiliary: false).Main;
        return hasBatch ? logits : RemoveBatchDimension(logits);
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc/>
    /// <remarks>A single image's class-index mask <c>[H, W]</c> gains the batch axis with the image, and class indices
    /// must name a class or be the ignored label.</remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
    {
        var (preparedInput, preparedTarget) = base.PrepareTrainingPair(input, target, draw);
        if (preparedTarget is null || preparedInput.Rank != 4) return (preparedInput, preparedTarget);
        if (preparedTarget.Rank == 2 && preparedInput.Shape[0] == 1)
            preparedTarget = Engine.Reshape(preparedTarget, new[] { 1, preparedTarget.Shape[0], preparedTarget.Shape[1] });
        if (_numClasses > 1 && Common.SegmentationTargets.IsClassLabels(preparedTarget, 2, _numClasses))
            Common.SegmentationTargets.ValidateClassLabels(preparedTarget, _numClasses, nameof(target), _options.IgnoreIndex);
        return (preparedInput, preparedTarget);
    }

    /// <summary>
    /// One step on the paper's objective (see <see cref="PIDNetObjective{T}"/>) against a target of class labels
    /// <c>[B, H, W]</c> or class maps <c>[B, classes, H, W]</c> (one-hot or soft) at the image's size. With a loss passed
    /// to the constructor, the standard step trains the main head's logits on it instead.
    /// </summary>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (!ReferenceEquals(LossFunction, _constructedLoss))
        {
            // A loss configured after construction leaves the ignored label out, as one passed to the constructor does.
            LossFunction = Common.IgnoreIndexMaskedLoss<T>.Apply(LossFunction, _options.IgnoreIndex, 2) ?? LossFunction;
            return false;
        }
        if (!_paperObjective) return false;
        if (!_useNativeMode) throw new InvalidOperationException("Training is not supported in ONNX mode. Use the native mode constructor for training.");
        var (image, labels) = PrepareTrainingPair(input, expectedOutput, 0);
        if (labels is null) throw new ArgumentNullException(nameof(expectedOutput));
        if (image.Rank != 4) throw new ArgumentException($"Training requires rank 3 [C,H,W] or 4 [B,C,H,W], got rank {input.Shape.Length}.", nameof(input));
        int batch = image.Shape[0], height = image.Shape[2], width = image.Shape[3];
        if (labels.Shape[0] != batch) throw new ArgumentException($"Batch size mismatch: input has {batch} but the target has {labels.Shape[0]}.", nameof(expectedOutput));
        var (target, valid) = Common.SegmentationTargets.MaskedOneHot(Engine, new[] { batch, _numClasses, height, width }, labels,
            _numClasses > 1 ? _options.IgnoreIndex : null);
        var network = Network;
        SetTrainingMode(true);
        try
        {
            TrainWithCustomObjective(image, target, (stepImage, stepTarget) =>
            {
                var (main, detail, boundary) = network.Forward(stepImage, withAuxiliary: true);
                if (detail is null || boundary is null)
                    throw new InvalidOperationException("PIDNet's training forward pass must return its auxiliary P and D heads.");
                return PIDNetObjective<T>.Compute(Engine, main, detail, boundary, stepTarget, valid);
            }, Optimizer);
        }
        finally
        {
            SetTrainingMode(false);
        }
        return true;
    }

    /// <inheritdoc />
    // The paper's objective, or a loss the rule above would first make leave the ignored label out.
    private protected override bool LearningRuleTakesStep(Tensor<T> input, Tensor<T> expectedOutput)
        => ReferenceEquals(LossFunction, _constructedLoss)
            ? _paperObjective
            : !ReferenceEquals(Common.IgnoreIndexMaskedLoss<T>.Apply(LossFunction, _options.IgnoreIndex, 2), LossFunction);

    /// <inheritdoc />
    /// <remarks>Every layer is sized at construction and <see cref="NeuralNetworkBase{T}.Layers"/> is not a chain.</remarks>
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
        var onnxInput = CvTensorOps<T>.ToOnnxFloat(input);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "images";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) };
        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();
        var result = CvTensorOps<T>.FromOnnxFloat(outputTensor);
        if (!hasBatch) result = RemoveBatchDimension(result); return result;
    }

    // AddBatchDimension / RemoveBatchDimension are inherited from SegmentationModelBase.
    #endregion

    #region Abstract Implementation
    /// <summary>
    /// Builds the official PIDNet for the selected size.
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
            throw new NotSupportedException("PIDNet builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new PIDNetNetwork<T>(Engine, layers, PIDNetConfiguration.For(_options.ModelSize, _channels, _numClasses));
        _network.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.Count;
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
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "PIDNet" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "ModelSize", _modelSize.ToString() }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };

    // Dispose of the ONNX session and the _disposed latch are handled by SegmentationModelBase.
    // NumClasses / InputHeight / InputWidth / IsOnnxMode / Segment / GetClassMap / GetProbabilityMap
    // all arrive from SemanticSegmentationBase with identical bodies.
    #endregion
}
