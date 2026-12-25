using System.IO;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Efficient;

/// <summary>
/// RepViT-SAM: SAM with a RepViT image encoder distilled from SAM's ViT-H, for real-time segmenting anything.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> RepViT-SAM segments any object you point at, like SAM, but its image encoder is a mobile
/// convolutional network (RepViT) that runs in real time on a phone. The prompt encoder and mask decoder are SAM's own.
/// </para>
/// <para>
/// <b>Technical Details:</b> the official network (THU-MIG/RepViT, <c>sam/repvit_sam/build_sam.py</c>
/// <c>build_sam_repvit</c>), checked against the official code and checkpoint:
/// - RepViT-M2.3 image encoder (the <c>repvit</c> table: widths 80, 160, 320, 640 over 7, 8, 36 and 3 blocks): a stem of
///   two stride-2 <c>Conv2d_BN</c>s with a GELU between them, then RepViT blocks (a re-parameterizable depthwise token
///   mixer <c>BN(Conv3x3-BN + Conv1x1 + x)</c>, squeeze-and-excitation on every other block, a residual GELU channel
///   mixer); the block entering the last stage keeps stride 1 (<c>stride if inp != 320 else 1</c>), so the 256-channel
///   neck reads a 64×64 grid
/// - SAM's prompt encoder and two-way mask decoder (ViT-B's: 256 wide, depth 2, 8 heads, MLP 2048), unchanged
/// - SetImage encodes once; prompts then only run the decoder
/// - SegmentEverything is SAM's automatic mask generator; Train is SAM's interactive training simulation (focal, dice
///   and IoU losses); the paper distills only the image encoder, from SAM ViT-H, as MobileSAM does
/// </para>
/// <para>
/// <b>Reference:</b> Wang et al., "RepViT-SAM: Towards Real-Time Segmenting Anything", arXiv 2023.
/// </para>
/// <para>Native RepViT-SAM checkpoints must match the image encoder and prompt decoder layout.
/// Compatible layouts load in place. Use the original release to open older checkpoints whose
/// weights cannot be mapped to this graph. Loading such a checkpoint throws <see cref="System.IO.InvalidDataException"/>.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.BinaryClassification,
///     inputHeight: 1024, inputWidth: 1024, inputDepth: 3, outputSize: 1);
/// var model = new RepViTSAM&lt;double&gt;(architecture);
/// model.SetImage(image);                                   // [3, H, W], pixel values 0..255
/// var result = model.SegmentFromBox(box);                  // [x0, y0, x1, y1] in the image's pixels
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("RepViT-SAM: Towards Real-Time Segmenting Anything", "https://arxiv.org/abs/2312.05760", Year = 2024, Authors = "Ao Wang, Hui Chen, Zijia Lin, Jungong Han, Guiguang Ding")]
[ArchitectureFromPaper("https://arxiv.org/abs/2304.02643",
    "RepViT-SAM replaces only SAM's image encoder (with RepViT-M2.3) and keeps SAM's prompt encoder and mask decoder unchanged, so it runs SAM's network with its own encoder.")]
public partial class RepViTSAM<T> : Common.PromptableSegmentationBase<T>, Foundation.ISamFamilyModel<T>
{
    private readonly RepViTSAMOptions _options;
    private SamNetwork<T>? _network;
    private protected override bool RequiresInPlaceLayerRestore => _network is not null;
    private SamPredictor<T>? _predictor;

    /// <summary>Draws the prompts SAM's interactive training simulates.</summary>
    private Random _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);

    internal bool UseNativeMode => _useNativeMode;

    /// <summary>The network (image encoder, prompt encoder and mask decoder).</summary>
    internal SamNetwork<T> Network => _network ?? throw new InvalidOperationException("The native network is not initialized.");

    /// <summary>The promptable inference over the network.</summary>
    private SamPredictor<T> Predictor => _predictor ??= new SamPredictor<T>(Engine, Network, SamImageTransform.LongestSide, this);

    Foundation.SamNetwork<T> Foundation.ISamFamilyModel<T>.SamNetwork => Network;

    Foundation.SamPredictor<T> Foundation.ISamFamilyModel<T>.SamPredictor => Predictor;

    /// <summary>Creates a trainable RepViT-SAM.</summary>
    /// <param name="architecture">The architecture; its input height and width set the encoder's square size (1024 by
    /// default).</param>
    /// <param name="optimizer">The optimizer (default: AdamW at <see cref="RepViTSAMOptions.LearningRate"/>).</param>
    /// <param name="lossFunction">Reported by the base; training minimizes SAM's focal, dice and IoU losses.</param>
    /// <param name="options">Model options.</param>
    public RepViTSAM(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        RepViTSAMOptions? options = null)
        : base(architecture, optimizer, lossFunction ?? MaskLoss(options ??= new RepViTSAMOptions()), 1)
    {
        _options = options ?? new RepViTSAMOptions(); Options = _options;
        _options.Validate();
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 1024;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1024;
        InitializeLayers();
    }

    /// <summary>Creates an inference-only RepViT-SAM from an ONNX model.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="onnxModelPath">Path to the ONNX model.</param>
    /// <param name="options">Model options.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    public RepViTSAM(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        RepViTSAMOptions? options = null)
        : base(architecture, onnxModelPath, ValidatedClassCount(options ??= new RepViTSAMOptions()))
    {
        _options = options ?? new RepViTSAMOptions(); Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 1024;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1024;
    }

    // Validates the options while the base initializer runs, so invalid options fail before the ONNX session opens.
    private static int ValidatedClassCount(RepViTSAMOptions options)
    {
        options.Validate();
        return 1;
    }

    /// <summary>
    /// RepViTSAM's default training recipe, taken from its options rather than the base's generic one.
    /// </summary>
    /// <remarks>A caller who passes their own optimizer still wins.</remarks>
    protected override double DefaultLearningRate => _options.LearningRate;

    /// <inheritdoc cref="DefaultLearningRate"/>
    protected override double DefaultWeightDecay => _options.WeightDecay;

    /// <summary>The loss the base reports: SAM's focal and dice terms on mask logits.</summary>
    private static ILossFunction<T> MaskLoss(RepViTSAMOptions options) => new CompositeLossWithLogits<T>(
        (new FocalLoss<T>(gamma: options.FocalGamma, alpha: options.FocalAlpha), options.MaskFocalWeight),
        (new DiceLoss<T>(), options.MaskDiceWeight));

    /// <summary>
    /// The network's configuration: RepViT-SAM's RepViT and SAM's prompt encoder and mask decoder, its encoder square
    /// sized to the architecture's longer side (rounded up to 16 pixels, the encoder's stride).
    /// </summary>
    internal static SamConfiguration Configuration(RepViTSAMOptions options, int height, int width, int channels)
    {
        int longer = Math.Max(height, width);
        return new SamConfiguration
        {
            ImageSize = (longer + 15) / 16 * 16,
            Channels = channels,
            Encoder = SamEncoderKind.RepViT,
            RepViT = RepViTConfiguration.RepViTSam(RepViTConfiguration.Stages4(options.StageWidths, options.StageDepths)),
        };
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("RepViT-SAM builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new SamNetwork<T>(Engine, layers, Configuration(_options, _height, _width, _channels));
        int seed = _options.Seed ?? 42;
        _network.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
        _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.Count;
    }

    /// <summary>Loads the official RepViT-SAM checkpoint's state dict (<c>image_encoder.</c>, <c>prompt_encoder.</c> and
    /// <c>mask_decoder.</c>).</summary>
    internal void LoadTorchWeights(Func<string, int[], double[]> read) => Network.LoadTorchWeights(read);

    /// <summary>The same, straight from <paramref name="source"/> into the layers.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    // ------------------------------------------------------------------ image setting and prompts

    /// <summary>The embedding of an image (pixel values in 0..255) brought to the encoder square.</summary>
    /// <remarks>From an ONNX file, the session's output for the image.</remarks>
    protected override Tensor<T> EncodeImage(Tensor<T> image) => _useNativeMode ? Predictor.Encode(image) : Predict(image);

    /// <inheritdoc />
    /// <remarks>From an ONNX file, the session's feature map is the embedding the prompts gate.</remarks>
    public override void SetImage(Tensor<T> image)
    {
        if (!_useNativeMode)
        {
            base.SetImage(image);
            return;
        }
        _imageEmbedding = Predictor.SetImage(image, EncodeImage);
        _imageSet = true;
    }

    /// <summary>The three ambiguity-aware masks for points <c>[k, 2]</c> (x, y in the image) with labels <c>[k]</c>
    /// (1 foreground, 0 background).</summary>
    public override PromptedSegmentationResult<T> SegmentFromPoints(Tensor<T> points, Tensor<T> labels)
    {
        EnsureImageSet();
        if (!_useNativeMode) return SamFeatureMapPrompts.FromPoints(RequireImageEmbedding(), points, labels);
        return Predictor.SegmentFromPoints(points, labels);
    }

    /// <summary>The mask for a box <c>[4]</c> (x0, y0, x1, y1 in the image): a single unambiguous mask.</summary>
    public override PromptedSegmentationResult<T> SegmentFromBox(Tensor<T> box)
    {
        EnsureImageSet();
        if (!_useNativeMode) return SamFeatureMapPrompts.FromBox(RequireImageEmbedding(), box);
        return Predictor.SegmentFromBox(box);
    }

    /// <summary>The mask for a mask prompt of logits: low-resolution logits <c>[4·g, 4·g]</c> (a previous result's low-resolution plane) or a map of the image's size <c>[H, W]</c>.</summary>
    public override PromptedSegmentationResult<T> SegmentFromMask(Tensor<T> mask)
    {
        EnsureImageSet();
        if (!_useNativeMode) return SamFeatureMapPrompts.FromMask(RequireImageEmbedding(), mask);
        return Predictor.SegmentFromMask(mask);
    }

    /// <summary>SAM's automatic mask generator with its default settings (a 32×32 point grid, predicted IoU above 0.88,
    /// stability at least 0.95, box non-maximum suppression at IoU 0.7).</summary>
    public override List<PromptedSegmentationResult<T>> SegmentEverything()
    {
        EnsureImageSet();
        if (!_useNativeMode) return SamFeatureMapPrompts.Everything(RequireImageEmbedding());
        return Predictor.SegmentEverything();
    }

    // ------------------------------------------------------------------ inference without prompts, and training

    /// <summary>The single-mask logits <c>[B, 1, H, W]</c> (or <c>[1, H, W]</c>) of images with no prompt.</summary>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var logits = Predictor.Forward(input);
        return hasBatch ? logits : RemoveBatchDimension(logits);
    }

    /// <inheritdoc/>
    /// <remarks>A model loaded from ONNX runs the exported model.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => _useNativeMode ? Forward(input) : PredictOnnx(input);

    // Each micro-batch must use the same interactive prompt objective as an ordinary batch.
    private protected override bool AccumulatesDeclaredObjective => true;

    /// <summary>
    /// One step of SAM's interactive training on an image <c>[C,H,W]</c> (or <c>[1,C,H,W]</c>) and its ground-truth mask
    /// (<c>H·W</c> values), or on a batch <c>[B,C,H,W]</c> and its masks: each image's prompt loop, averaged
    /// (<see cref="SamTraining{T}.Declare"/>).
    /// </summary>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (!_useNativeMode) throw new InvalidOperationException("Training is not supported in ONNX mode. Use the native mode constructor for training.");
        var training = new SamTraining<T>(Engine, Network, _options.MaskFocalWeight, _options.MaskDiceWeight, _options.FocalGamma, _options.FocalAlpha, Predictor);
        return new[] { training.Declare(input, expectedOutput, _trainingRandom) };
    }

    /// <summary>
    /// The interactive objective draws each step's prompts on the host (the prompt kind, the rounds without a new point)
    /// and samples corrective points from the step's own predictions, which a compiled training plan would replay as
    /// constants, so this model trains on the eager tape.
    /// </summary>
    protected override bool SupportsFusedCompiledTraining => false;

    /// <inheritdoc />
    /// <remarks>Adds the prompt encoder's Fourier matrix, which is not a layer parameter.</remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        SamNetwork<T>.DeclareFourierMatrix(state, () => _network);
    }

    /// <inheritdoc />
    /// <remarks>Every layer is sized at construction and <see cref="NeuralNetworkBase{T}.Layers"/> is not a chain.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    /// <remarks>Native prediction returns one mask at the input resolution, independent of the last decoder layer.</remarks>
    public override int[] GetOutputShape() => _useNativeMode ? new[] { 1, _height, _width } : base.GetOutputShape();

    /// <inheritdoc />
    public override Dictionary<int, Tensor<T>> GetLayerActivations(Tensor<T> input) =>
        _useNativeMode ? Network.ObserveLayerActivations(() => Predict(input)) : base.GetLayerActivations(input);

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
        if (!hasBatch) result = RemoveBatchDimension(result);
        return result;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "RepViTSAM" },
            { "InputHeight", _height },
            { "InputWidth", _width },
            { "NumClasses", _numClasses },
            { "UseNativeMode", _useNativeMode },
            { "NumLayers", Layers.Count },
        },
        ModelDataProvider = () => SerializeForMetadata()
    };
}
