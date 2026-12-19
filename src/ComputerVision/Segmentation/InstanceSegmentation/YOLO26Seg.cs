using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Augmentation.Image;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;
using AiDotNet.ModelLoading;

namespace AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;

/// <summary>
/// YOLO26-Seg: the Ultralytics YOLO26 end-to-end instance segmentation network (yolo26-seg.yaml).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> an instance segmenter finds each object in an image and gives it a box, a class and its own
/// pixel mask, so two touching objects of one class stay separate. The network predicts, for every cell of three
/// feature grids (strides 8, 16 and 32), a box, class scores and 32 mask coefficients, plus 32 shared "prototype"
/// masks; an object's mask is its coefficients mixed over the prototypes.
/// </para>
/// <para>
/// <b>Architecture</b> (built from the library's YOLO blocks exactly as the model's ultralytics YAML lays them out):
/// <list type="bullet">
/// <item>Backbone: YOLO11's layout with <c>SPPF(k=5, n=3, shortcut)</c> (unactivated reduction) and <c>C2PSA</c>.</item>
/// <item>Neck: PAN-FPN with <c>C3k2</c> blocks; the last is the attention form (<c>Bottleneck</c> + <c>PSABlock</c>).</item>
/// <item>Head: <c>Segment26</c>, end to end: the one-to-one branches with one distance per box side (no DFL), corner boxes,
/// selection by top-k instead of NMS, and <c>Proto26</c>, which fuses P4 and P5 into the prototypes.</item>
/// </list>
/// The default options give the paper's default configuration at the selected model size (depth, width and
/// maximum-channel multipliers of the YAML's scales).
/// </para>
/// <para>
/// <b>Output:</b> <see cref="Common.SegmentationModelBase{T}.Predict"/> returns what the ultralytics model returns at
/// inference, <c>[B, 4 + NumClasses + 32, A]</c> over the <c>A</c> grid cells of the three levels: the decoded box
/// (centre and size, or corners for the end-to-end YOLO26, in input pixels), the sigmoid class scores and the raw mask
/// coefficients. Inputs whose sides are not multiples of 32 are padded at the bottom and right, as ultralytics'
/// letterbox pads. <see cref="DetectInstances"/> applies ultralytics' post-processing: confidence threshold,
/// class-aware NMS (top-k for YOLO26), and each kept box's mask <c>sigmoid(coefficients · prototypes) &gt; 0.5</c>,
/// upsampled bilinearly and cropped to the box.
/// </para>
/// <para>
/// <b>Training:</b> <see cref="TrainInstances"/> trains with ultralytics' YOLO26 loss (<c>E2ELoss</c> over
/// <c>SegmentLoss26</c>): both heads, 0.8 times the one-to-many loss plus 0.2 times the one-to-one loss at first,
/// the one-to-many weight falling linearly to 0.1 over <see cref="YOLO26SegOptions.TrainingEpochs"/> epochs of
/// <see cref="YOLO26SegOptions.StepsPerEpoch"/> steps each, each loss with
/// task-aligned assignment that also scores the predicted masks, BCE classes, CIoU and L1 box losses, per-instance mask
/// BCE over the prototypes and the <c>Proto26</c> semantic loss. <c>Train</c> fits the prediction tensor to a target of
/// the same shape with the configured loss.
/// </para>
/// <para><b>Reference:</b> Ultralytics YOLO26 (2025), https://github.com/ultralytics/ultralytics.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.Medium)]
[ResearchPaper("Ultralytics YOLO", "https://github.com/ultralytics/ultralytics")]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, TensorAxis.Length,
    Direction = TensorLayoutDirection.Output, BatchOptional = true,
    Note = "Per grid cell: four box values, the sigmoid class scores and 32 mask coefficients (ultralytics' Segment output).")]
public partial class YOLO26Seg<T> : Common.InstanceSegmentationBase<T>
{
    private readonly YOLO26SegOptions _options;
    private readonly YOLO26SegModelSize _modelSize;
    private YoloSegmentationRuntime<T>? _runtime;

    // TrainInstances steps taken; places the loss in its one-to-many/one-to-one schedule (persisted with the model).
    private long _trainingSteps;

    internal bool UseNativeMode => _useNativeMode;

    internal YOLO26SegModelSize ModelSize => _modelSize;

    internal YoloSegmentationNetwork<T> Network => Runtime.Network;

    private YoloSegmentationRuntime<T> Runtime
        => _runtime ?? throw new InvalidOperationException("The native network is not initialized (ONNX mode has none).");

    /// <summary>Creates the native network.</summary>
    /// <param name="architecture">Input geometry (channels; height and width only describe the default input).</param>
    /// <param name="optimizer">Optimizer for <c>Train</c>; AdamW by default.</param>
    /// <param name="lossFunction">Loss for <c>Train</c>.</param>
    /// <param name="options">Model size and class count; the defaults are the paper's.</param>
    public YOLO26Seg(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        YOLO26SegOptions? options = null)
        : base(architecture, optimizer, lossFunction, (options ??= new YOLO26SegOptions()).NumClasses)
    {
        options.Validate();
        _options = options;
        Options = _options;
        _modelSize = _options.ModelSize;
        InitializeLayers();
    }

    /// <summary>Wraps an exported ONNX model.</summary>
    /// <param name="architecture">Input geometry.</param>
    /// <param name="onnxModelPath">Path to the ONNX file.</param>
    /// <param name="options">Model size and class count.</param>
    public YOLO26Seg(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        YOLO26SegOptions? options = null)
        : base(architecture, onnxModelPath, (options ??= new YOLO26SegOptions()).NumClasses)
    {
        options.Validate();
        _options = options;
        Options = _options;
        _modelSize = _options.ModelSize;
        InitializeLayers();
    }

    private static AiDotNet.Models.Options.ModelSize Scale(YOLO26SegModelSize size) => size switch
    {
        YOLO26SegModelSize.N => AiDotNet.Models.Options.ModelSize.Nano,
        YOLO26SegModelSize.S => AiDotNet.Models.Options.ModelSize.Small,
        YOLO26SegModelSize.M => AiDotNet.Models.Options.ModelSize.Medium,
        YOLO26SegModelSize.L => AiDotNet.Models.Options.ModelSize.Large,
        YOLO26SegModelSize.X => AiDotNet.Models.Options.ModelSize.XLarge,
        _ => throw new ArgumentOutOfRangeException(nameof(size), size, "Unknown model size."),
    };

    /// <summary>Loads an ultralytics state dict (<c>SegmentationModel.state_dict()</c> names) into the native network.</summary>
    internal void LoadTorchWeights(TorchTensorSource source) => Runtime.LoadTorchWeights(source);

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? Forward(input) : PredictOnnx(input);

    /// <inheritdoc/>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var predictions = Runtime.Run(input).Predictions;
        return hasBatch ? predictions : RemoveBatchDimension(predictions);
    }

    /// <summary>The native output is per grid cell, not per pixel, so it is not resampled to the input. An ONNX export's
    /// dense class map <c>[(B,) classes, h, w]</c> is resampled to the input's size, so the instances decoded from it
    /// have the image's resolution; an export with the YOLO head's <c>[B, 4 + nc + 32, A]</c> output has no map to
    /// resample and passes unchanged.</summary>
    private protected override bool ResamplesToInputResolution => !_useNativeMode;

    /// <summary>
    /// The cell count depends on both padded sides at once (<c>Σ (H/s)·(W/s)</c>), which no per-axis relation states, so
    /// this declines rather than guessing.
    /// </summary>
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => null;

    /// <inheritdoc/>
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var onnxInput = CvTensorOps<T>.ToOnnxFloat(input);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "images";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) };
        using var results = _onnxSession.Run(inputs);
        var result = CvTensorOps<T>.FromOnnxFloat(results.First().AsTensor<float>());
        if (!hasBatch) result = RemoveBatchDimension(result);
        return result;
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _runtime is not null) return;
        if (!_useNativeMode)
        {
            ClearLayers();
            return;
        }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("YOLO26Seg builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _runtime = new YoloSegmentationRuntime<T>(YoloSegmentationFamily.V26, Scale(_modelSize), _numClasses, _channels, layers);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.Count;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "YOLO26Seg" },
            { "InputHeight", _height },
            { "InputWidth", _width },
            { "NumClasses", _numClasses },
            { "ModelSize", _modelSize.ToString() },
            { "UseNativeMode", _useNativeMode },
            { "NumLayers", Layers.Count }
        },
        ModelDataProvider = () => SerializeForMetadata()
    };

    /// <summary>
    /// One training step with the ultralytics segmentation loss (see the class remarks) on a batch of images and their
    /// objects.
    /// </summary>
    /// <param name="input">Images <c>[B, C, H, W]</c> scaled to [0, 1], with sides that are multiples of 32.</param>
    /// <param name="targets">Per image, its objects: class, normalized box and mask over the input (an empty list for
    /// an image with none). Masks are reduced to a quarter of the image, as ultralytics trains them.</param>
    public void TrainInstances(Tensor<T> input, IReadOnlyList<IReadOnlyList<InstanceSegmentationTrainingTarget<T>>> targets)
    {
        if (!_useNativeMode) throw new InvalidOperationException("Training is not supported in ONNX mode.");
        var runtime = Runtime;
        var batch = runtime.PrepareTargets(input, targets);
        double oneToManyWeight = NextOneToManyWeight;
        TrainWithCustomObjective(input, input, (images, _) => runtime.TrainingObjective(images, batch, oneToManyWeight));
        _trainingSteps++;
    }

    /// <summary>The one-to-many loss weight the next <see cref="TrainInstances"/> step uses.</summary>
    internal double NextOneToManyWeight
        => YoloSegmentationLoss<T>.OneToManyWeightAt((int)Math.Min(_trainingSteps / _options.StepsPerEpoch, int.MaxValue),
            _options.TrainingEpochs);

    /// <summary>
    /// The loss assigns targets on the host from each step's predictions, which a compiled training plan would replay
    /// as constants, so this model trains eagerly.
    /// </summary>
    protected override bool SupportsFusedCompiledTraining => false;

    /// <inheritdoc/>
    public override InstanceSegmentationResult<T> DetectInstances(Tensor<T> image)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (!_useNativeMode)
            return YoloSegmentationRuntime<T>.DenseInstances(Predict(image), _numClasses, MaxInstances, ConfidenceThreshold, NmsThreshold, "YOLO26Seg");
        // Evaluation-mode forward (batch-norm running statistics); the caller's mode is restored either way.
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                return Runtime.DetectInstances(image, MaxInstances, ConfidenceThreshold, NmsThreshold);
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <summary>
    /// Per-pixel class scores <c>[classes, H, W]</c> for one image: each class's score is the highest confidence among
    /// its detected instances whose mask covers the pixel (0 where none does). <see cref="Common.SegmentationModelBase{T}.Predict"/>
    /// keeps the raw detection output. An ONNX export's dense map is returned as
    /// <see cref="Common.SegmentationModelBase{T}.Predict"/> returns it, its scores unfiltered.
    /// </summary>
    /// <param name="image">One image <c>[C, H, W]</c> or <c>[1, C, H, W]</c>.</param>
    public override Tensor<T> Segment(Tensor<T> image)
        => _useNativeMode ? YoloSegmentationRuntime<T>.ClassScores(DetectInstances(image), _numClasses) : base.Segment(image);

    /// <inheritdoc />
    /// <remarks>The network is a graph (backbone, neck and head with skips), not a chain of its layers, so a training
    /// forward runs it as <see cref="Forward"/> does.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);
}
