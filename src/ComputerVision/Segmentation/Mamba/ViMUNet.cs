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
/// ViM-UNet: Vision Mamba for medical image segmentation in U-Net.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Medical image segmentation with Mamba. Biomedical image analysis.
///
/// Common use cases:
/// - Medical image segmentation with Mamba
/// - Biomedical image analysis
/// - Efficient U-Net alternative
/// - Long-range dependency modeling in medical images
/// </para>
/// <para>
/// <b>Architecture:</b> ViM-UNet as torch_em builds it (<c>get_vimunet_model</c>): a Vision Mamba encoder (Vim-Tiny by
/// default: width 192, 24 bidirectional Mamba layers, 16-pixel patches, a class token in the middle of the sequence, an
/// absolute position table, RMSNorm) whose tokens (all but the sequence's first, as torch_em drops it) form a feature
/// map on the patch grid, and torch_em's UNETR decoder without skip connections: a chain of four bilinear upsampling
/// blocks (512, 256, 128, 64 channels, each with a 3x3 convolution, BatchNorm and ReLU), three decoder levels that
/// upsample and concatenate the middle channels of those maps, a last upsampling, a head on the concatenation with the
/// finest map, a 1x1 convolution and a sigmoid. The encoder's image is square: <c>max(H, W)</c> of the architecture
/// rounded up to 16 pixels (1024, the reference's, when the architecture gives none); smaller inputs are padded with
/// zeros at the bottom and right and the output cropped back, as torch_em's UNETR does.
/// </para>
/// <para>
/// The output is the sigmoid probabilities, one channel per class, as the reference's. The default loss is torch_em's
/// <see cref="ChannelwiseDiceLoss{T}"/> (Dice per channel, summed), the loss the reference trains with; pass another
/// loss to the constructor to change it.
/// <see cref="ViMUNetOptions.DropRate"/> is the encoder's stochastic-depth rate.
/// </para>
/// <para>
/// <b>Reference:</b> Archit and Pape, "ViM-UNet: Vision Mamba for Biomedical Segmentation", arXiv 2024.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a ViM-UNet model for biomedical image segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3, outputSize: 14);
/// var model = new ViMUNet&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new ViMUNet&lt;double&gt;(architecture,
///     options: new ViMUNetOptions { NumClasses = 14, DropRate = 0, ModelSize = VisionMambaModelSize.Tiny });
///
/// // Or load a pre-trained ONNX model for medical image analysis
/// var onnxModel = new ViMUNet&lt;double&gt;(architecture, "vimunet.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Healthcare)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("ViM-UNet: Vision Mamba for Biomedical Segmentation", "https://arxiv.org/abs/2404.07705", Year = 2024, Authors = "Archit and Pape")]
[ArchitectureFromPaper("https://arxiv.org/abs/2401.09417",
    "ViM-UNet's encoder is the Vision Mamba network (Archit and Pape 2024, section 2: torch_em's get_vim_encoder builds Vim with its middle class token and bidirectional v2 layers); only the UNETR decoder is new, so it runs on the Vision Mamba network.")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4, DecayRate = 0.9, StepSize = 10,
                Schedule = LearningRateSchedulerType.ReduceOnPlateau, ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Source = "Archit and Pape 2024: Adam with an initial learning rate of 1e-4 and reduction on plateau, over 100k iterations. The plateau settings are the authors' training script (torch-em experiments/vision-mamba/vimunet/run_livecell.py at 4c1ab1d, the ViM-UNet release): ReduceLROnPlateau with factor 0.9 and patience 10.")]
public partial class ViMUNet<T> : Common.SemanticSegmentationBase<T>
{
    private readonly ViMUNetOptions _options;

    #region Fields
    // Only ViMUNet's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from SemanticSegmentationBase -> SegmentationModelBase.
    private ViMUNetNetwork<T>? _network;

    /// <summary>Draws stochastic-depth decisions during training.</summary>
    private Random _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);
    #endregion

    #region Properties
    // SupportsTraining, NumClasses, InputHeight, InputWidth and IsOnnxMode are inherited from
    // SegmentationModelBase and say exactly the same thing.
    internal bool UseNativeMode => _useNativeMode;

    /// <summary>The native network (none in ONNX mode).</summary>
    internal ViMUNetNetwork<T> Network
        => _network ?? throw new InvalidOperationException("The native network is not initialized (ONNX mode has none).");

    // The encoder's square image: the larger side rounded up to the 16-pixel patch.
    private int ImageSize => (Math.Max(_height, _width) + 15) / 16 * 16;
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes ViMUNet in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: the paper's Adam recipe).</param>
    /// <param name="lossFunction">Loss function (default: <see cref="ChannelwiseDiceLoss{T}"/>, torch_em's per-channel Dice).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable ViMUNet model.
    /// </para>
    /// </remarks>
    public ViMUNet(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        ViMUNetOptions? options = null)
        : base(architecture, optimizer, Common.IgnoreIndexMaskedLoss<T>.Apply(lossFunction, (options ??= new ViMUNetOptions()).IgnoreIndex, 2)
            ?? new ChannelwiseDiceLoss<T>(spatialDimensions: 2, ignoreIndex: options.IgnoreIndex),
            (options ??= new ViMUNetOptions()).NumClasses)
    {
        options.Validate();
        _options = options; Options = _options;
        ApplyViMUNetInputFallback(architecture);
        InitializeLayers();
    }

    /// <summary>
    /// Re-applies ViMUNet's 1024x1024 fallback (the reference encoder's image size) for architectures that carry no
    /// input geometry.
    /// </summary>
    private void ApplyViMUNetInputFallback(NeuralNetworkArchitecture<T> architecture)
    {
        if (architecture.InputHeight <= 0) _height = 1024;
        if (architecture.InputWidth <= 0) _width = 1024;
    }

    /// <summary>
    /// Initializes ViMUNet in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained ViMUNet from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public ViMUNet(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ViMUNetOptions? options = null)
        : base(architecture, onnxModelPath, ValidatedClasses(options ??= new ViMUNetOptions()))
    {
        _options = options; Options = _options;
        ApplyViMUNetInputFallback(architecture);
        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options fail before the ONNX session opens.
    private static int ValidatedClasses(ViMUNetOptions options)
    {
        options.Validate();
        return options.NumClasses;
    }
    #endregion

    #region Private Methods
    /// <summary>Loads torch_em's ViM-UNet state dict (<c>encoder.*</c>, the decoder's modules).</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    /// <inheritdoc />
    /// <remarks>The sigmoid probabilities <c>[B, classes, H, W]</c> (or <c>[classes, H, W]</c>) at the image's size.</remarks>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var output = Network.Forward(input, IsTrainingMode, _trainingRandom);
        return hasBatch ? output : RemoveBatchDimension(output);
    }

    /// <summary>The native output has the input's resolution already; an ONNX export's logits are resampled as before.</summary>
    private protected override bool ResamplesToInputResolution => !_useNativeMode;

    /// <inheritdoc/>
    /// <remarks>With the default per-channel Dice loss, a class-index mask <c>[B, H, W]</c> (or <c>[B, 1, H, W]</c>)
    /// becomes per-class channel masks; each index must name a class. With an ignored label (the loss's ignore index,
    /// from <see cref="AiDotNet.Models.Options.SegmentationModelOptions.IgnoreIndex"/> by default) the checked labels go to the loss as they are,
    /// which one-hots them and masks the ignored pixels out. Channel masks and other losses' targets pass unchanged.</remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
    {
        var (preparedInput, preparedTarget) = base.PrepareTrainingPair(input, target, draw);
        if (preparedTarget is null || !_useNativeMode || LossFunction is not ChannelwiseDiceLoss<T> dice || preparedInput.Rank != 4)
            return (preparedInput, preparedTarget);
        if (preparedTarget.Rank == 2 && preparedInput.Shape[0] == 1)
            preparedTarget = Engine.Reshape(preparedTarget, new[] { 1, preparedTarget.Shape[0], preparedTarget.Shape[1] });
        if (dice.IgnoreIndex is int ignored && _numClasses >= 2 && Common.SegmentationTargets.IsClassLabels(preparedTarget, 2, _numClasses))
        {
            Common.SegmentationTargets.ValidateClassLabels(preparedTarget, _numClasses, nameof(target), ignored);
            return (preparedInput, preparedTarget);
        }
        return (preparedInput, Common.SegmentationTargets.ChannelTarget(Engine, preparedTarget, 2, _numClasses, nameof(target)));
    }

    /// <summary>Per-class probabilities: the native network ends in a sigmoid per channel (torch_em's ViM-UNet), so they
    /// are its output as it is; an ONNX export's logits are normalized by the base.</summary>
    public override Tensor<T> GetProbabilityMap(Tensor<T> image)
        => _useNativeMode ? Segment(image) : base.GetProbabilityMap(image);

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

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
    /// Builds the encoder and decoder (Vim-Tiny or Vim-Small, the torch_em UNETR decoder).
    /// </summary>
    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("ViMUNet builds the paper's network; custom layers are not supported.");
        var encoder = new VimConfiguration
        {
            ImageHeight = ImageSize,
            ImageWidth = ImageSize,
            Channels = _channels,
            PatchSize = 16,
            Stride = 16,
            Dim = _options.ModelSize == VisionMambaModelSize.Small ? 384 : 192,
            Depth = 24,
            StateDim = 16,
            DropPathRate = _options.DropRate,
            ClassToken = true,
        };
        var layers = new List<LayerBase<T>>();
        _network = new ViMUNetNetwork<T>(Engine, layers, encoder, _numClasses);
        int seed = _options.Seed ?? 42;
        _network.Encoder.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
        _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1);
        Layers.AddRange(layers);
        _encoderLayerEnd = _network.Encoder.OwnedLayers.Count;
    }

    // UpdateParameters folded one enumeration the base already folds. Removed under AIDN082.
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
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "ViMUNet" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "ModelSize", _options.ModelSize.ToString() }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };

    // Dispose is inherited from SegmentationModelBase, which already disposes the ONNX session.
    // ViMUNet owns no further unmanaged resources.
    #endregion

    #region ISemanticSegmentation Implementation

    // NumClasses, InputHeight, InputWidth, IsOnnxMode and Segment come from SegmentationModelBase.
    // GetClassMap and GetProbabilityMap come from SemanticSegmentationBase over Segment(image).

    #endregion
}
