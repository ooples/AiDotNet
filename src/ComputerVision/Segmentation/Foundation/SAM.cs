using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// Segment Anything Model (SAM): the first promptable foundation model for image segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> SAM can segment any object in any image given a prompt (point click,
/// bounding box, or text). It was trained on the SA-1B dataset containing over 1 billion masks
/// across 11 million images, making it extremely versatile.
///
/// Common use cases:
/// - Interactive object selection in image editors
/// - Automatic mask generation for datasets
/// - Zero-shot transfer to new domains without fine-tuning
/// - Foundation for downstream segmentation tasks
/// </para>
/// <para>
/// <b>Technical Details:</b> the official network (facebookresearch/segment-anything), checked against the official code:
/// - ViT-B/L/H image encoder on 16x16 patches, windowed and global attention with relative positions, and a neck
/// - Prompt encoder for points, boxes and masks (random Fourier positions)
/// - Two-way transformer mask decoder with an IoU prediction head
/// - Ambiguity-aware: three masks for a single point
/// - SetImage encodes once (longest side resized to the encoder size); prompts then only run the decoder
/// - SegmentEverything is the official automatic mask generator; Train is the paper's interactive training simulation
/// </para>
/// <para>
/// <b>Reference:</b> Kirillov et al., "Segment Anything", ICCV 2023.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a SAM model for promptable image segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.BinaryClassification,
///     inputHeight: 1024, inputWidth: 1024, inputDepth: 3, outputSize: 1);
/// var model = new SAM&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new SAM&lt;double&gt;(architecture,
///     options: new SAMOptions { ModelSize = SAMModelSize.ViTHuge });
///
/// // Or load a pre-trained ONNX model for zero-shot segmentation
/// var onnxModel = new SAM&lt;double&gt;(architecture, "sam_vit_h.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Segment Anything", "https://arxiv.org/abs/2304.02643", Year = 2023, Authors = "Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C. Berg, Wan-Yen Lo, Piotr Dollár, Ross Girshick")]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.999, LearningRate = 8e-4,
                WeightDecay = 0.1, ReferenceBatchSize = 256, WarmupSteps = 250,
                LayerwiseLearningRateDecay = 0.8,
                Schedule = LearningRateSchedulerType.MultiStep, DecayRate = 0.1,
                Milestones = [60000, 86666],
                Source = "Kirillov et al. 2023, Training recipe: AdamW with beta1 0.9, beta2 0.999, linear warmup for 250 iterations, initial rate 8e-4 after warmup, decreased 10x at 60k and again at 86666 iterations over a 90k-iteration run, batch size 256, weight decay 0.1, layer-wise learning rate decay 0.8.")]
public partial class SAM<T> : Common.PromptableSegmentationBase<T>, ISamFamilyModel<T>
{
    private readonly SAMOptions _options;
    private SamNetwork<T>? _network;

    /// <summary>Draws the prompts SAM's interactive training simulates.</summary>
    private Random _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);

    private SamPredictor<T>? _predictor;

    internal bool UseNativeMode => _useNativeMode;
    internal SAMModelSize ModelSize => _options.ModelSize;

    /// <summary>The network (image encoder, prompt encoder and mask decoder).</summary>
    internal SamNetwork<T> Network => _network ?? throw new InvalidOperationException("The native network is not initialized.");

    /// <summary>The promptable inference over the network (SamPredictor).</summary>
    private SamPredictor<T> Predictor => _predictor ??= new SamPredictor<T>(Engine, Network, SamImageTransform.LongestSide, this);

    SamNetwork<T> ISamFamilyModel<T>.SamNetwork => Network;

    SamPredictor<T> ISamFamilyModel<T>.SamPredictor => Predictor;

    /// <summary>Creates a trainable SAM.</summary>
    /// <param name="architecture">The architecture; its input height and width are the encoder's square size (1024 by
    /// default).</param>
    /// <param name="optimizer">The optimizer (default: the paper's AdamW recipe).</param>
    /// <param name="lossFunction">Reported by the base; training minimizes the paper's focal, dice and IoU losses.</param>
    /// <param name="options">Model options.</param>
    public SAM(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        SAMOptions? options = null)
        : base(architecture, optimizer, lossFunction ?? MaskLoss(options ??= new SAMOptions()), 1)
    {
        _options = options ?? new SAMOptions(); Options = _options;
        _options.Validate();
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 1024;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1024;
        InitializeLayers();
    }

    /// <summary>Creates an inference-only SAM from an ONNX model.</summary>
    public SAM(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        SAMOptions? options = null)
        : base(architecture, onnxModelPath, ValidatedClassCount(options ??= new SAMOptions()))
    {
        _options = options ?? new SAMOptions(); Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 1024;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1024;
    }

    // Validates the options while the base initializer runs, so invalid options fail before the ONNX session opens.
    private static int ValidatedClassCount(SAMOptions options)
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
                "SAM loaded from ONNX runs the exported model's prompt-free forward (Predict) only; it takes no image "
                + "to prompt. Use the native constructor (and load its weights) to prompt with points, boxes or masks.");
    }

    /// <inheritdoc />
    public override bool SupportsPointPrompts => _useNativeMode;

    /// <inheritdoc />
    public override bool SupportsBoxPrompts => _useNativeMode;

    /// <inheritdoc />
    public override bool SupportsMaskPrompts => _useNativeMode;

    /// <summary>The loss the base reports: the paper's focal and dice terms on mask logits.</summary>
    private static ILossFunction<T> MaskLoss(SAMOptions options) => new CompositeLossWithLogits<T>(
        (new FocalLoss<T>(gamma: options.FocalGamma, alpha: options.FocalAlpha), options.MaskFocalWeight),
        (new DiceLoss<T>(), options.MaskDiceWeight));

    /// <summary>
    /// The official configuration of the selected size, its encoder square sized to the architecture's longer side
    /// (rounded up to the 16-pixel patch). As the official predictor, an image of any aspect is resized so its longer
    /// side is the encoder size and zero-padded to the square (<see cref="EncodeImage"/>, ResizeLongestSide and
    /// Sam.preprocess), so a non-square architecture needs no square input.
    /// </summary>
    private SamConfiguration Configuration()
    {
        int longer = Math.Max(_height, _width);
        int imageSize = (longer + 15) / 16 * 16;
        return SamConfiguration.For(_options.ModelSize) with
        {
            ImageSize = imageSize,
            Channels = _channels,
            EncoderDim = _options.EncoderDim,
            EncoderDepth = _options.EncoderDepth,
            EncoderHeads = _options.EncoderHeads,
            GlobalAttention = _options.GlobalAttentionBlocks,
        };
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("SAM builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new SamNetwork<T>(Engine, layers, Configuration());
        int seed = _options.Seed ?? 42;
        _network.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
        _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.Count;
    }

    /// <inheritdoc />
    /// <remarks>The image encoder's embeddings, then each of its blocks; the neck, the prompt encoder and the mask decoder
    /// train at the full rate.</remarks>
    protected override IReadOnlyList<IReadOnlyList<Tensor<T>>> GetLearningRateDepthGroups()
        => _network is null
            ? Array.Empty<IReadOnlyList<Tensor<T>>>()
            : _network.ImageEncoder.DepthGroups.Select(layers => LearningRateDepthGroup(layers)).ToList();

    /// <summary>Loads an official SAM checkpoint's state dict.</summary>
    internal void LoadTorchWeights(Func<string, int[], double[]> read) => Network.LoadTorchWeights(read);

    /// <summary>The same, straight from <paramref name="source"/> into the layers.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    // ------------------------------------------------------------------ image setting and prompts (SamPredictor)

    /// <summary>The embedding of an image (pixel values in 0..255, as the official pixel mean and std expect), resized
    /// so its longer side is the encoder size and zero-padded to a square.</summary>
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
    /// (1 foreground, 0 background), as SamPredictor gives them with multimask output.</summary>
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

    /// <summary>
    /// The mask for a mask prompt of logits: either low-resolution logits <c>[4·g, 4·g]</c> (a previous result's
    /// <see cref="PromptedSegmentationResult{T}.LowResLogits"/> plane, SamPredictor's <c>mask_input</c>), or a map of the
    /// image's size <c>[H, W]</c>, which is brought to the prompt resolution the way the image reaches the encoder
    /// (longest side resized, padded to a square) and then downscaled 4×.
    /// </summary>
    public override PromptedSegmentationResult<T> SegmentFromMask(Tensor<T> mask)
    {
        RequireNativePrompting();
        EnsureImageSet();
        return Predictor.SegmentFromMask(mask);
    }

    /// <summary>
    /// The official automatic mask generator with its default settings: a 32×32 grid of foreground points, three masks
    /// per point, kept when the predicted IoU exceeds 0.88 and the stability score (offset 1.0) reaches 0.95, then box
    /// non-maximum suppression at IoU 0.7, highest predicted IoU first.
    /// </summary>
    public override List<PromptedSegmentationResult<T>> SegmentEverything()
    {
        RequireNativePrompting();
        EnsureImageSet();
        return Predictor.SegmentEverything();
    }

    // ------------------------------------------------------------------ inference without prompts, and training

    /// <summary>The single-mask logits <c>[B, 1, H, W]</c> (or <c>[1, H, W]</c>) of images at the encoder size with no
    /// prompt: the decoder's output tokens alone over the "no mask" embedding.</summary>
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
    /// One step of SAM's training (Kirillov et al. 2023, Appendix A) on an image <c>[C,H,W]</c> (at most the encoder
    /// size) and its ground-truth mask (<c>H·W</c> values), or on a batch <c>[B,C,H,W]</c> and one mask per image, each
    /// image's objective averaged into one optimizer step: see <see cref="SamTraining{T}"/>.
    /// </summary>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (!_useNativeMode) throw new InvalidOperationException("Training is not supported in ONNX mode. Use the native mode constructor for training.");
        var training = new SamTraining<T>(Engine, Network, _options.MaskFocalWeight, _options.MaskDiceWeight, _options.FocalGamma, _options.FocalAlpha, Predictor);
        return new[] { training.Declare(input, expectedOutput, _trainingRandom) };
    }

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

    /// <inheritdoc/>
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var inputData = new float[input.Length];
        var values = input.ToArray();
        for (int i = 0; i < input.Length; i++) inputData[i] = Convert.ToSingle(values[i]);
        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "pixel_values";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) };
        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();
        var outputData = new T[outputTensor.Length];
        for (int i = 0; i < outputTensor.Length; i++) outputData[i] = NumOps.FromDouble(outputTensor.GetValue(i));
        var result = new Tensor<T>(outputTensor.Dimensions.ToArray(), new Vector<T>(outputData));
        if (!hasBatch) result = RemoveBatchDimension(result);
        return result;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "SAM" },
            { "InputHeight", _height },
            { "InputWidth", _width },
            { "ModelSize", _options.ModelSize.ToString() },
            { "UseNativeMode", _useNativeMode },
            { "NumLayers", Layers.Count },
        },
        ModelDataProvider = () => SerializeForMetadata()
    };
}
