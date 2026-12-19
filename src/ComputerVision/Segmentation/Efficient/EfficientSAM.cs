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
/// EfficientSAM: a plain ViT encoder pretrained by SAM-leveraged masked image modeling (SAMI), with SAM's design of prompt encoder and mask decoder.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> EfficientSAM segments any object you point at or box, like SAM, with a small plain ViT (ViT-Tiny or ViT-Small) that learned to reproduce SAM's image features. Prompts are points and boxes.
/// </para>
/// <para>
/// <b>Technical Details:</b> the official network (yformer/EfficientSAM), checked against the official code:
/// - Plain ViT image encoder (ViT-T by default: width 192, 3 heads; ViT-S: 384, 6 heads; 12 blocks of global attention)
///   on 16-pixel patches, the 224-pixel pretraining position table bicubically resized to the grid, and SAM's neck
/// - EfficientSAM's prompt encoder: up to six points (a box is its two corners), padded with invalid points
/// - EfficientSAM's mask decoder: SAM's two-way transformer and hypernetworks with GELU and a GroupNorm upscaling
/// - Images are resized to the 1024 square (bilinear) and normalized with the ImageNet mean and std; masks are
///   resized bicubically back to the image
/// - SetImage encodes once; prompts then only run the decoder; there is no mask prompt
/// - SegmentEverything is SAM's automatic mask generator; Train is SAM's interactive training simulation (focal, dice
///   and IoU losses), the recipe the paper fine-tunes with
/// </para>
/// <para>
/// <b>Reference:</b> Xiong et al., "EfficientSAM: Leveraged Masked Image Pretraining for Efficient Segment Anything", CVPR 2024.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.BinaryClassification,
///     inputHeight: 1024, inputWidth: 1024, inputDepth: 3, outputSize: 1);
/// var model = new EfficientSAM&lt;double&gt;(architecture);
/// model.SetImage(image);                                   // [3, H, W], pixel values 0..255
/// var result = model.SegmentFromBox(box);                  // [x0, y0, x1, y1] in the image's pixels
/// // Every tunable is set through the options object; these are the defaults:
/// var custom = new EfficientSAM&lt;double&gt;(architecture, options: new EfficientSAMOptions { EncoderDim = 384, EncoderHeads = 6 /* EfficientSAM-S */ });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("EfficientSAM: Leveraged Masked Image Pretraining for Efficient Segment Anything", "https://arxiv.org/abs/2312.00863", Year = 2024, Authors = "Yunyang Xiong, Bala Varadarajan, Lemeng Wu, Xiaoyu Xiang, Fanyi Xiao, Chenchen Zhu, Xiaoliang Dai, Dilin Wang, Fei Sun, Forrest Iandola, Raghuraman Krishnamoorthi, Vikas Chandra")]
[ArchitectureFromPaper("https://arxiv.org/abs/2304.02643",
    "EfficientSAM keeps SAM's two-way-transformer mask decoder and prompt encoder design with a plain ViT encoder, so it runs SAM's network in EfficientSAM's style.")]
public partial class EfficientSAM<T> : Common.PromptableSegmentationBase<T>, Foundation.ISamFamilyModel<T>
{
    private readonly EfficientSAMOptions _options;
    private SamNetwork<T>? _network;
    private SamPredictor<T>? _predictor;

    /// <summary>Draws the prompts SAM's interactive training simulates.</summary>
    private Random _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);

    internal bool UseNativeMode => _useNativeMode;

    /// <summary>The network (image encoder, prompt encoder and mask decoder).</summary>
    internal SamNetwork<T> Network => _network ?? throw new InvalidOperationException("The native network is not initialized.");

    /// <summary>The promptable inference over the network.</summary>
    private SamPredictor<T> Predictor => _predictor ??= new SamPredictor<T>(Engine, Network, SamImageTransform.SquareBilinear, this);

    Foundation.SamNetwork<T> Foundation.ISamFamilyModel<T>.SamNetwork => Network;

    Foundation.SamPredictor<T> Foundation.ISamFamilyModel<T>.SamPredictor => Predictor;

    /// <summary>EfficientSAM's prompt encoder takes points and boxes only.</summary>
    public override bool SupportsMaskPrompts => false;

    /// <summary>Creates a trainable EfficientSAM.</summary>
    /// <param name="architecture">The architecture; its input height and width set the encoder's square size (1024 by
    /// default).</param>
    /// <param name="optimizer">The optimizer.</param>
    /// <param name="lossFunction">Reported by the base; training minimizes SAM's focal, dice and IoU losses.</param>
    /// <param name="options">Model options.</param>
    public EfficientSAM(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        EfficientSAMOptions? options = null)
        : base(architecture, optimizer, lossFunction ?? MaskLoss(options ??= new EfficientSAMOptions()), 1)
    {
        _options = options ?? new EfficientSAMOptions(); Options = _options;
        _options.Validate();
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 1024;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1024;
        InitializeLayers();
    }

    /// <summary>Creates an inference-only EfficientSAM from an ONNX model.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="onnxModelPath">Path to the ONNX model.</param>
    /// <param name="options">Model options.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    public EfficientSAM(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        EfficientSAMOptions? options = null)
        : base(architecture, onnxModelPath, ValidatedClassCount(options ??= new EfficientSAMOptions()))
    {
        _options = options ?? new EfficientSAMOptions(); Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 1024;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1024;
    }

    // Validates the options while the base initializer runs, so invalid options fail before the ONNX session opens.
    private static int ValidatedClassCount(EfficientSAMOptions options)
    {
        options.Validate();
        return 1;
    }

    /// <summary>A model loaded from ONNX runs the exported model's prompt-free forward (<c>Predict</c>) only: it has no
    /// image encoder whose embedding the prompts could be decoded against.</summary>
    private void RequireNativePrompting()
    {
        if (!_useNativeMode)
            throw new NotSupportedException(
                "EfficientSAM loaded from ONNX runs the exported model's prompt-free forward (Predict) only; it takes no image "
                + "to prompt. Use the native constructor (and load its weights) to prompt with points, boxes or masks.");
    }

    /// <inheritdoc />
    public override bool SupportsPointPrompts => _useNativeMode;

    /// <inheritdoc />
    public override bool SupportsBoxPrompts => _useNativeMode;

    /// <summary>The loss the base reports: SAM's focal and dice terms on mask logits.</summary>
    private static ILossFunction<T> MaskLoss(EfficientSAMOptions options) => new CompositeLossWithLogits<T>(
        (new FocalLoss<T>(gamma: options.FocalGamma, alpha: options.FocalAlpha), options.MaskFocalWeight),
        (new DiceLoss<T>(), options.MaskDiceWeight));

    /// <inheritdoc />
    protected override double DefaultLearningRate => _options.LearningRate;

    /// <inheritdoc />
    protected override double DefaultWeightDecay => _options.WeightDecay;

    /// <summary>
    /// The network's configuration: the plain ViT from the options and EfficientSAM's prompt encoder and mask decoder, its encoder square sized to the architecture's longer side (rounded up to
    /// 16 pixels).
    /// </summary>
    private SamConfiguration Configuration()
    {
        int longer = Math.Max(_height, _width);
        int imageSize = (longer + 15) / 16 * 16;
        var o = _options;
        return new SamConfiguration
        {
            ImageSize = imageSize,
            Channels = _channels,
            Encoder = SamEncoderKind.PlainViT,
            EncoderDim = o.EncoderDim,
            EncoderDepth = o.EncoderDepth,
            EncoderHeads = o.EncoderHeads,
            MlpRatio = o.MlpRatio,
            RelativePositions = false,
            GlobalAttention = Enumerable.Range(0, o.EncoderDepth).ToArray(),
            DecoderStyle = SamDecoderStyle.EfficientSam,
            MaxPromptPoints = o.MaxPromptPoints,
            // EfficientSam.preprocess normalizes 0..1 images by the ImageNet mean and std; on 0..255 pixels that is
            // 255 times both.
            PixelMean = new[] { 0.485 * 255, 0.456 * 255, 0.406 * 255 },
            PixelStd = new[] { 0.229 * 255, 0.224 * 255, 0.225 * 255 },
        };
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("EfficientSAM builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new SamNetwork<T>(Engine, layers, Configuration());
        int seed = _options.Seed ?? 42;
        _network.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
        _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.Count;
    }

    /// <summary>Loads an official EfficientSAM checkpoint's state dict (<c>image_encoder.</c>, <c>prompt_encoder.</c> and
    /// <c>mask_decoder.</c>).</summary>
    internal void LoadTorchWeights(Func<string, int[], double[]> read) => Network.LoadTorchWeights(read);

    /// <summary>The same, straight from <paramref name="source"/> into the layers.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    // ------------------------------------------------------------------ image setting and prompts

    /// <summary>The embedding of an image (pixel values in 0..255) brought to the encoder square.</summary>
    protected override Tensor<T> EncodeImage(Tensor<T> image) => Predictor.Encode(image);

    /// <inheritdoc />
    public override void SetImage(Tensor<T> image)
    {
        RequireNativePrompting();
        // The model's own EncodeImage encodes the image, so a subclass that overrides it still decides the embedding.
        _imageEmbedding = Predictor.SetImage(image, EncodeImage);
        _imageSet = true;
    }

    /// <summary>The three ambiguity-aware masks for points <c>[k, 2]</c> (x, y in the image) with labels <c>[k]</c>
    /// (1 foreground, 0 background).</summary>
    public override PromptedSegmentationResult<T> SegmentFromPoints(Tensor<T> points, Tensor<T> labels)
    {
        RequireNativePrompting();
        EnsureImageSet();
        return Predictor.SegmentFromPoints(points, labels);
    }

    /// <summary>The mask for a box <c>[4]</c> (x0, y0, x1, y1 in the image): a single unambiguous mask.</summary>
    public override PromptedSegmentationResult<T> SegmentFromBox(Tensor<T> box)
    {
        RequireNativePrompting();
        EnsureImageSet();
        return Predictor.SegmentFromBox(box);
    }

    /// <summary>Not supported: EfficientSAM's prompt encoder has no mask prompt.</summary>
    public override PromptedSegmentationResult<T> SegmentFromMask(Tensor<T> mask)
    {
        RequireNativePrompting();
        EnsureImageSet();
        return Predictor.SegmentFromMask(mask);
    }

    /// <summary>SAM's automatic mask generator with its default settings (a 32×32 point grid, predicted IoU above 0.88,
    /// stability at least 0.95, box non-maximum suppression at IoU 0.7).</summary>
    public override List<PromptedSegmentationResult<T>> SegmentEverything()
    {
        RequireNativePrompting();
        EnsureImageSet();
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

    /// <summary>
    /// One step of SAM's interactive training on an image <c>[C,H,W]</c> (or <c>[1,C,H,W]</c>) and its ground-truth mask
    /// (<c>H·W</c> values), or on a batch <c>[B,C,H,W]</c> and its masks: each image's prompt loop, averaged
    /// (<see cref="SamTraining{T}.Declare"/>).
    /// </summary>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (!_useNativeMode) throw new InvalidOperationException("Training is not supported in ONNX mode. Use the native mode constructor for training.");
        var training = new SamTraining<T>(Engine, Network, _options.MaskFocalWeight, _options.MaskDiceWeight, _options.FocalGamma, _options.FocalAlpha, Predictor);
        return new[] { SamTraining<T>.Declare(Engine, input, expectedOutput, (image, mask) => training.Objective(image, mask, _trainingRandom)) };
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
            { "ModelName", "EfficientSAM" },
            { "InputHeight", _height },
            { "InputWidth", _width },
            { "UseNativeMode", _useNativeMode },
            { "NumLayers", Layers.Count },
        },
        ModelDataProvider = () => SerializeForMetadata()
    };
}
