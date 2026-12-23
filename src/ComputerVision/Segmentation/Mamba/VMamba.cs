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

namespace AiDotNet.ComputerVision.Segmentation.Mamba;

/// <summary>
/// VMamba: Visual State Space Model with Cross-Scan for 2D understanding.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Hierarchical visual feature extraction. Semantic segmentation backbone.
///
/// Common use cases:
/// - Hierarchical visual feature extraction
/// - Semantic segmentation backbone
/// - Dense prediction with global receptive field
/// - Efficient alternative to Swin Transformer
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Cross-Scan Module (CSM) for 2D-aware state space scanning
/// - 4-way scanning to capture all spatial relationships
/// - Hierarchical architecture similar to Swin Transformer
/// - Linear complexity with global effective receptive field
/// </para>
/// <para>
/// <b>Reference:</b> Liu et al., "VMamba: Visual State Space Model", NeurIPS 2024.
/// </para>
/// <para>
/// <b>Architecture:</b> the official segmentation model (MzeroMiko/VMamba, segmentation/configs/vssm1/upernet_vssm_*),
/// built by <c>VMambaNetwork</c>: the channel-first VSSM backbone (a two-convolution stem to 1/4, four stages of VSS
/// blocks whose SS2D mixer runs the 2D selective scan in four directions, stride-2 convolution downsampling, a LayerNorm
/// on each stage's output), mmseg's UperNet decode head (512 wide, pyramid pooling 1, 2, 3, 6) on the four stages and its
/// FCN auxiliary head (256 wide) on the third. <see cref="VMambaModelSize"/> selects VMamba-T (96 wide, depths
/// 2-2-8-2, SSM ratio 1), -S (96, 2-2-15-2, ratio 2) or -B (128, 2-2-15-2, ratio 2), with the configs' drop-path rates
/// 0.2, 0.3 and 0.6; with 150 classes these are 61.9M, 81.8M and 122.1M parameters (published: 62M, 82M, 122M).
/// <see cref="Models.Options.SegmentationModelOptions.DropRate"/> is the heads' dropout (0.1 in the configs). The decode
/// head predicts at 1/4 of the image and <see cref="Common.SegmentationModelBase{T}.Predict"/> resizes the logits to it.
/// </para>
/// <para>
/// <b>Training:</b> without a loss passed to the constructor, a step minimizes the decode head's pixel cross-entropy
/// plus 0.4 times the auxiliary head's, both on logits resized to the target (mmseg's loss weights).
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a VMamba model for hierarchical semantic segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 150);
/// var model = new VMamba&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new VMamba&lt;double&gt;(architecture,
///     options: new VMambaOptions { NumClasses = 150, DropRate = 0.1, ModelSize = VMambaModelSize.Tiny });
///
/// // Or load a pre-trained ONNX model with cross-scan mechanism
/// var onnxModel = new VMamba&lt;double&gt;(architecture, "vmamba.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("VMamba: Visual State Space Model", "https://arxiv.org/abs/2401.10166", Year = 2024, Authors = "Liu et al.")]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.999, LearningRate = 1e-3,
                WeightDecay = 0.05, MinLearningRate = 0, ReferenceBatchSize = 1024,
                WarmupFraction = 0.0667,
                Phase = TrainingPhase.PreTraining,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Liu et al. 2024: AdamW with betas (0.9, 0.999), an initial learning rate of 1e-3, weight decay 0.05 and a cosine decay scheduler, trained from scratch for 300 epochs with a 20-epoch warm-up at a batch size of 1024.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 6e-5,
                Phase = TrainingPhase.FineTuning,
                Source = "Liu et al. 2024: downstream training sets the learning rate to 6e-5.")]
public partial class VMamba<T> : Common.SemanticSegmentationBase<T>
{
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
        => PaperOptimizerFactory.VerifyHandBuilt(
            this, CreateAdamWOptimizer(DefaultLearningRate, DefaultWeightDecay));
    private readonly VMambaOptions _options;
    protected override double DefaultLearningRate => _options.LearningRate;
    protected override double DefaultWeightDecay => _options.WeightDecay;

    #region Fields
    // Only VMamba's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from SemanticSegmentationBase -> SegmentationModelBase.
    private readonly VMambaModelSize _modelSize;
    // True when a multiclass model got no loss at construction: a step then trains both heads as mmseg does. A binary
    // model (one class) keeps the base's binary cross-entropy, whose standard step has a learning signal.
    private readonly bool _paperObjective;
    // The loss in place after construction. A loss configured later (SetLossFunction) replaces it and takes the standard step.
    private readonly ILossFunction<T>? _constructedLoss;
    private VMambaNetwork<T>? _network;
    private Random _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);
    #endregion

    #region Properties
    // SupportsTraining, NumClasses, InputHeight, InputWidth and IsOnnxMode are inherited from
    // SegmentationModelBase and say exactly the same thing.
    internal bool UseNativeMode => _useNativeMode;
    internal VMambaModelSize ModelSize => _modelSize;

    internal VMambaNetwork<T> Network
        => _network ?? throw new InvalidOperationException("The native network is not initialized (ONNX mode has none).");
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes VMamba in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW with the options' learning rate and weight decay).</param>
    /// <param name="lossFunction">Loss on the decode head's logits; by default a step trains both heads with
    /// mmseg's weighted cross-entropies.</param>
    /// <param name="options">Optional model options.</param>
    public VMamba(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        VMambaOptions? options = null)
        : base(architecture, optimizer, lossFunction, ValidatedClasses(options ??= new VMambaOptions()))
    {
        _options = options; Options = _options;
        _paperObjective = lossFunction is null && _numClasses > 1;
        _constructedLoss = LossFunction;
        ApplyVMambaInputFallback(architecture);
        _modelSize = _options.ModelSize;
        InitializeLayers();
    }

    /// <summary>
    /// Restores VMamba's own 512x512 fallback for unspecified input geometry: the segmentation configs' crop.
    /// </summary>
    private void ApplyVMambaInputFallback(NeuralNetworkArchitecture<T> architecture)
    {
        if (architecture.InputHeight <= 0) _height = 512;
        if (architecture.InputWidth <= 0) _width = 512;
    }

    /// <summary>
    /// Initializes VMamba in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    public VMamba(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        VMambaOptions? options = null)
        // The base's ONNX constructor already validates the path, sets ONNX mode, resolves the input
        // geometry and opens the InferenceSession - the same lines this used to repeat.
        : base(architecture, onnxModelPath, ValidatedClasses(options ??= new VMambaOptions()))
    {
        _options = options; Options = _options;
        ApplyVMambaInputFallback(architecture);
        _modelSize = _options.ModelSize;
        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options fail before anything is built.
    private static int ValidatedClasses(VMambaOptions options)
    {
        options.Validate();
        return options.NumClasses;
    }
    #endregion

    #region Private Methods
    /// <inheritdoc />
    /// <remarks>The decode head's class logits at 1/4 of the image; <c>Predict</c> resizes them to the image.</remarks>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4; if (!hasBatch) input = AddBatchDimension(input);
        var logits = Network.Forward(input, IsTrainingMode, _trainingRandom, withAuxiliary: false).Logits;
        return hasBatch ? logits : RemoveBatchDimension(logits);
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <summary>
    /// One step on the decode head's pixel cross-entropy plus 0.4 of the auxiliary head's (mmseg's loss weights), both on
    /// logits resized to the target, against class labels <c>[B, H, W]</c> or class maps <c>[B, classes, H, W]</c>
    /// (one-hot or soft) at the image's size. With a loss passed to the constructor, the standard step trains the decode
    /// head's logits on it instead.
    /// </summary>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (!_paperObjective || !ReferenceEquals(LossFunction, _constructedLoss)) return false;
        if (!_useNativeMode) throw new InvalidOperationException("Training is not supported in ONNX mode. Use the native mode constructor for training.");
        var (image, labels) = PrepareTrainingPair(input, expectedOutput, 0);
        if (labels is null) throw new ArgumentNullException(nameof(expectedOutput));
        if (image.Rank != 4) throw new ArgumentException($"Training requires rank 3 [C,H,W] or 4 [B,C,H,W], got rank {input.Shape.Length}.", nameof(input));
        int batch = image.Shape[0], height = image.Shape[2], width = image.Shape[3];
        // One image's class-index mask [H, W] gains the batch axis with the image before the batch sizes are compared.
        if (labels.Rank == 2 && batch == 1) labels = Engine.Reshape(labels, new[] { 1, labels.Shape[0], labels.Shape[1] });
        if (labels.Shape[0] != batch) throw new ArgumentException($"Batch size mismatch: input has {batch} but the target has {labels.Shape[0]}.", nameof(expectedOutput));
        if (_numClasses > 1 && Common.SegmentationTargets.IsClassLabels(labels, 2, _numClasses))
            Common.SegmentationTargets.ValidateClassLabels(labels, _numClasses, nameof(expectedOutput));
        var target = Common.SegmentationTargets.OneHot(Engine, new[] { batch, _numClasses, height, width }, labels);
        var network = Network;
        SetTrainingMode(true);
        try
        {
            TrainWithCustomObjective(image, target, (stepImage, stepTarget) =>
            {
                var (logits, auxiliary) = network.Forward(stepImage, training: true, _trainingRandom, withAuxiliary: true);
                var auxTensor = auxiliary ?? throw new InvalidOperationException("VMamba's training forward must emit auxiliary logits.");
                int h = stepTarget.Shape[2], w = stepTarget.Shape[3];
                return Engine.TensorAdd(
                    Common.SegmentationTargets.MeanCrossEntropy(Engine, SpatialResampling.Resize(Engine, logits, h, w), stepTarget, null, 1.0),
                    Common.SegmentationTargets.MeanCrossEntropy(Engine, SpatialResampling.Resize(Engine, auxTensor, h, w), stepTarget, null,
                        network.Configuration.AuxiliaryWeight));
            }, Optimizer);
        }
        finally
        {
            SetTrainingMode(false);
        }
        return true;
    }

    /// <inheritdoc />
    // The condition under which the rule above takes the step.
    private protected override bool LearningRuleTakesStep(Tensor<T> input, Tensor<T> expectedOutput)
        => _paperObjective && ReferenceEquals(LossFunction, _constructedLoss);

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

    // AddBatchDimension and RemoveBatchDimension are inherited from SegmentationModelBase.
    #endregion

    #region Abstract Implementation
    /// <summary>
    /// Builds the official VMamba UperNet segmenter for the selected size.
    /// </summary>
    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("VMamba builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        var configuration = _options.NetworkConfiguration is { } custom
            ? custom with { Channels = _channels, Classes = _numClasses }
            : VMambaConfiguration.For(_options.ModelSize, _channels, _numClasses, _options.DropRate);
        _network = new VMambaNetwork<T>(Engine, layers, configuration);
        int seed = _options.Seed ?? 42;
        _network.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
        _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.IndexOf(_network.Head.PoolConvs[0].Conv);
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Collects metadata describing this model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "VMamba" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "ModelSize", _modelSize.ToString() }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };

    // Dispose is inherited from SegmentationModelBase, which already disposes the ONNX session.
    // VMamba owns no further unmanaged resources.
    #endregion
}
