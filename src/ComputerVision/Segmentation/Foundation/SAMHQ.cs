using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// HQ-SAM (SAM-HQ): Segment Anything with a high-quality output token and global-local feature fusion.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> HQ-SAM segments any object you point at, like SAM, but draws much sharper mask boundaries and
/// thin structures. It keeps SAM's image encoder, prompt encoder and mask decoder and adds a small learned "HQ" token
/// that looks at both early (detailed) and late (semantic) image features.
/// </para>
/// <para>
/// <b>Technical Details:</b> the official network (SysCV/sam-hq, <c>build_sam_hq</c>), checked against the official
/// code and checkpoints:
/// - SAM's ViT image encoder (ViT-B/L/H) and prompt encoder, unchanged
/// - SAM's two-way mask decoder with one more output token (<c>hf_token</c>) whose 3-layer MLP (<c>hf_mlp</c>) gives the
///   HQ mask's weights
/// - Global-local fusion: the first global-attention block's ViT features (early, local detail) and the final 256-channel
///   embedding (global context) are each upscaled 4× by two 2×2 transposed convolutions (LayerNorm and GELU between) to
///   32 channels and added to the decoder's upscaled mask features refined by two 3×3 convolutions
/// - The output is SAM's mask (the first mask token's, or with multimask output the one of highest predicted IoU) plus
///   the HQ mask (<c>hq_token_only=False</c>, the predictor's default)
/// - Train is sam-hq's training (train/train.py): SAM stays frozen and only the HQ token, its MLP and the fusion layers
///   learn, from one box, ten-point or noisy-mask prompt per image, with binary cross-entropy plus dice on the HQ token's
///   mask alone (<c>hq_token_only=True</c>); like train.py it does not clip the gradients unless MaxGradNorm is set
/// - EncoderLayerCount, when set, is the ViT's number of blocks (the global-attention blocks kept at their relative depths)
/// </para>
/// <para>
/// <b>Reference:</b> Ke et al., "Segment Anything in High Quality", NeurIPS 2023.
/// </para>
/// <para>Native HQ-SAM checkpoints must match the encoder and mask-decoder layer layout.
/// Compatible layouts load in place. Use the original release to open older checkpoints whose
/// weights cannot be mapped to this graph. Loading such a checkpoint throws <see cref="System.IO.InvalidDataException"/>.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.BinaryClassification,
///     inputHeight: 1024, inputWidth: 1024, inputDepth: 3, outputSize: 1);
/// var model = new SAMHQ&lt;double&gt;(architecture, options: new SAMHQOptions { ModelSize = SAMHQModelSize.ViTLarge });
/// model.SetImage(image);                                   // [3, H, W], pixel values 0..255
/// var result = model.SegmentFromBox(box);                  // [x0, y0, x1, y1] in the image's pixels
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Segment Anything in High Quality", "https://arxiv.org/abs/2306.01567", Year = 2023, Authors = "Lei Ke, Mingqiao Ye, Martin Danelljan, Yifan Liu, Yu-Wing Tai, Chi-Keung Tang, Fisher Yu")]
[ArchitectureFromPaper("https://arxiv.org/abs/2304.02643",
    "HQ-SAM keeps SAM's image encoder, prompt encoder and mask decoder and adds the HQ output token and global-local feature fusion to the decoder, so it runs SAM's network with the HQ decoder enabled.")]
public partial class SAMHQ<T> : Common.PromptableSegmentationBase<T>, ISamFamilyModel<T>, AiDotNet.Interfaces.ITrainingObjectiveProvider<T>
{
    /// <inheritdoc />
    /// <remarks>The logits are brought back to the input's size.</remarks>
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => SpatialStrideContract(inputRank, 1);

    private readonly SAMHQOptions _options;
    private SamNetwork<T>? _network;
    private protected override bool RequiresInPlaceLayerRestore => _network is not null;
    private SamPredictor<T>? _predictor;

    /// <summary>Draws the prompts of sam-hq's training (the prompt kind, the box, points and mask noise).</summary>
    private Random _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);

    internal bool UseNativeMode => _useNativeMode;
    internal SAMHQModelSize ModelSize => _options.ModelSize;

    /// <summary>The network (image encoder, prompt encoder and HQ mask decoder).</summary>
    internal SamNetwork<T> Network => _network ?? throw new InvalidOperationException("The native network is not initialized.");

    /// <summary>The promptable inference over the network.</summary>
    private SamPredictor<T> Predictor => _predictor ??= new SamPredictor<T>(Engine, Network, SamImageTransform.LongestSide, this);

    SamNetwork<T> ISamFamilyModel<T>.SamNetwork => Network;

    SamPredictor<T> ISamFamilyModel<T>.SamPredictor => Predictor;

    /// <summary>Creates a trainable HQ-SAM.</summary>
    /// <param name="architecture">The architecture; its input height and width set the encoder's square size (1024 by
    /// default).</param>
    /// <param name="optimizer">The optimizer.</param>
    /// <param name="lossFunction">Reported by the base; training minimizes sam-hq's cross-entropy and dice losses.</param>
    /// <param name="options">Model options (default: HQ-SAM ViT-L).</param>
    public SAMHQ(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        SAMHQOptions? options = null)
        : base(architecture, optimizer, lossFunction ?? MaskLoss(options ??= new SAMHQOptions()), 1)
    {
        _options = options ?? new SAMHQOptions(); Options = _options;
        _options.Validate();
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 1024;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1024;
        InitializeLayers();
    }

    /// <summary>Creates an inference-only HQ-SAM from an ONNX model.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="onnxModelPath">Path to the ONNX model.</param>
    /// <param name="options">Model options.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    public SAMHQ(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        SAMHQOptions? options = null)
        : base(architecture, onnxModelPath, ValidatedClassCount(options ??= new SAMHQOptions()))
    {
        _options = options ?? new SAMHQOptions(); Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 1024;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1024;
    }

    // Validates the options while the base initializer runs, so invalid options fail before the ONNX session opens.
    private static int ValidatedClassCount(SAMHQOptions options)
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
                "HQ-SAM loaded from ONNX runs the exported model's prompt-free forward (Predict) only; it takes no image "
                + "to prompt. Use the native constructor (and load its weights) to prompt with points, boxes or masks.");
    }

    /// <inheritdoc />
    public override bool SupportsPointPrompts => _useNativeMode;

    /// <inheritdoc />
    public override bool SupportsBoxPrompts => _useNativeMode;

    /// <inheritdoc />
    public override bool SupportsMaskPrompts => _useNativeMode;

    /// <summary>The loss the base reports: sam-hq's cross-entropy (the focal term with γ 0 and α 0.5, weighted 2) and dice
    /// terms on mask logits.</summary>
    private static ILossFunction<T> MaskLoss(SAMHQOptions options) => new CompositeLossWithLogits<T>(
        (new FocalLoss<T>(gamma: options.FocalGamma, alpha: options.FocalAlpha), options.MaskFocalWeight),
        (new DiceLoss<T>(), options.MaskDiceWeight));

    /// <summary>
    /// The official configuration of the selected size (SAM's ViT and prompt encoder, HQ-SAM's mask decoder), its encoder
    /// square sized to the architecture's longer side (rounded up to the 16-pixel patch); the internal encoder scale narrows
    /// and shortens that size's ViT in proportion, and EncoderLayerCount sets its block count.
    /// </summary>
    internal static SamConfiguration Configuration(SAMHQOptions options, int height, int width, int channels)
    {
        int longer = Math.Max(height, width);
        var preset = SamConfiguration.For(options.ModelSize switch
        {
            SAMHQModelSize.ViTBase => SAMModelSize.ViTBase,
            SAMHQModelSize.ViTLarge => SAMModelSize.ViTLarge,
            SAMHQModelSize.ViTHuge => SAMModelSize.ViTHuge,
            _ => throw new NotSupportedException($"HQ-SAM size {options.ModelSize} is not supported."),
        });
        if (options.EncoderScale is { } scale) preset = preset.WithEncoderScaledDown(scale.Width, scale.Depth);
        if (options.EncoderLayerCount is { } blocks) preset = preset.WithEncoderDepth(blocks);
        return preset with
        {
            ImageSize = (longer + 15) / 16 * 16,
            Channels = channels,
            EncoderDim = options.EncoderDim ?? preset.EncoderDim,
            EncoderDepth = options.EncoderDepth ?? preset.EncoderDepth,
            EncoderHeads = options.EncoderHeads ?? preset.EncoderHeads,
            GlobalAttention = options.GlobalAttentionBlocks is { } global ? (int[])global.Clone() : preset.GlobalAttention,
            HighQuality = true,
        };
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("HQ-SAM builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new SamNetwork<T>(Engine, layers, Configuration(_options, _height, _width, _channels));
        int seed = _options.Seed ?? 42;
        _network.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
        _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.Count;
    }

    /// <summary>Loads an official HQ-SAM checkpoint's state dict (<c>image_encoder.</c>, <c>prompt_encoder.</c> and
    /// <c>mask_decoder.</c>, with the HQ decoder's <c>hf_token</c>, <c>hf_mlp</c>, <c>compress_vit_feat</c>,
    /// <c>embedding_encoder</c> and <c>embedding_maskfeature</c>).</summary>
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

    /// <summary>One mask for points <c>[k, 2]</c> (x, y in the image) with labels <c>[k]</c> (1 foreground, 0
    /// background): SAM's highest-IoU multimask candidate fused with the HQ-Output token's mask, and its IoU score, as
    /// sam-hq's predictor returns with hq_token_only False.</summary>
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
    /// The official automatic mask generator with its default settings: a 32×32 grid of foreground points, one mask per
    /// point (SAM's multimask of highest predicted IoU fused with the HQ mask), kept when the predicted IoU exceeds 0.88 and the stability score (offset 1.0) reaches 0.95, then box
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

    // Micro-batches must optimize the same HQ mask objective and keep the base SAM frozen.
    private protected override bool AccumulatesDeclaredObjective => true;

    /// <summary>Accumulated steps collect their own parameters. Keep the same frozen SAM weights as the declared objective.</summary>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
        => _network?.HighQualityParameters() ?? base.SelectTrainableParametersForTraining(parameters);

    /// <summary>
    /// One step of sam-hq's training (train/train.py) on an image <c>[C,H,W]</c> (at most the encoder size) and its
    /// ground-truth mask (<c>H·W</c> values), or on a batch <c>[B,C,H,W]</c> and one mask per image, each image's objective
    /// averaged into one optimizer step: only the HQ decoder's additions are trained; see <see cref="SamTraining{T}"/>.
    /// </summary>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (!_useNativeMode) throw new InvalidOperationException("Training is not supported in ONNX mode. Use the native mode constructor for training.");
        return new[] { Objective(input, expectedOutput) };
    }

    private AiDotNet.Training.TrainingObjective<T> Objective(Tensor<T> input, Tensor<T> expectedOutput)
        => new SamTraining<T>(Engine, Network, _options.MaskFocalWeight, _options.MaskDiceWeight, _options.FocalGamma, _options.FocalAlpha, Predictor)
            .Declare(input, expectedOutput, _trainingRandom);

    /// <inheritdoc/>
    TrainingObjectiveKind AiDotNet.Interfaces.ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    /// <inheritdoc/>
    Tensor<T> AiDotNet.Interfaces.ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <summary>The objective Train descends, its prompts and loss points drawn from a fixed seed and the training generator
    /// then put back (the Mask2Former family's evaluation), so the value is a function of the weights alone.</summary>
    T AiDotNet.Interfaces.ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
        => Common.Mask2FormerNetwork<T>.EvaluateTrainingObjective(this, _useNativeMode ? new Func<Tensor<T>, Tensor<T>, Tensor<T>>(ObjectiveLoss) : null, input, target, _trainingRandom);

    private Tensor<T> ObjectiveLoss(Tensor<T> input, Tensor<T> target)
    {
        var objective = Objective(input, target);
        return objective.Loss(objective.Data);
    }

    /// <summary>
    /// The objective's prompts are drawn on the host each step (the prompt kind, the points, the noisy mask) and handed to
    /// the step as data; this model trains on the eager tape.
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

    /// <inheritdoc/>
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

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "SAMHQ" },
            { "InputHeight", _height },
            { "InputWidth", _width },
            { "ModelSize", _options.ModelSize.ToString() },
            { "UseNativeMode", _useNativeMode },
            { "NumLayers", Layers.Count },
        },
        ModelDataProvider = () => SerializeForMetadata()
    };
}
