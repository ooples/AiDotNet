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
/// SlimSAM: SAM ViT-B pruned (alternate slimming) and distilled from SAM with 0.1% of its data.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> SlimSAM is SAM with most of its image encoder pruned away: the same ViT, but much narrower. It keeps SAM's prompts and masks and needs a fraction of the compute.
/// </para>
/// <para>
/// <b>Technical Details:</b> the official network (czg1225/SlimSAM), checked against the official code:
/// - SAM's ViT-B image encoder with the pruned widths of the released uniform models: SlimSAM-77 (the default:
///   width 168, MLP 696, 12 heads of 14) or SlimSAM-50 (width 384, MLP 1536, 12 heads of 32); 12 blocks, windowed
///   (14) and global attention (blocks 2, 5, 8, 11) with decomposed relative positions; the 256-channel neck
/// - SAM's prompt encoder and two-way mask decoder, unchanged
/// - SetImage encodes once; prompts then only run the decoder
/// - SegmentEverything is SAM's automatic mask generator; Train is SAM's interactive training simulation (focal, dice
///   and IoU losses), the recipe the paper fine-tunes with (the paper prunes and distills from SAM ViT-B)
/// </para>
/// <para>
/// <b>Reference:</b> Chen et al., "SlimSAM: 0.1% Data Makes Segment Anything Slim", NeurIPS 2024.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.BinaryClassification,
///     inputHeight: 1024, inputWidth: 1024, inputDepth: 3, outputSize: 1);
/// var model = new SlimSAM&lt;double&gt;(architecture);
/// model.SetImage(image);                                   // [3, H, W], pixel values 0..255
/// var result = model.SegmentFromBox(box);                  // [x0, y0, x1, y1] in the image's pixels
/// // Every tunable is set through the options object; these are the defaults:
/// var custom = new SlimSAM&lt;double&gt;(architecture, options: new SlimSAMOptions { EncoderDim = 384, MlpDim = 1536 /* SlimSAM-50 */ });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SlimSAM: 0.1% Data Frees Slim Segment Anything Model", "https://arxiv.org/abs/2312.05284", Year = 2023, Authors = "Zigeng Chen, Gongfan Fang, Xinyin Ma, Xinchao Wang")]
[ArchitectureFromPaper("https://arxiv.org/abs/2304.02643",
    "SlimSAM is SAM ViT-B pruned to narrower widths; its prompt encoder and mask decoder are SAM's, so it runs SAM's network at the pruned sizes.")]
public partial class SlimSAM<T> : Common.PromptableSegmentationBase<T>, Foundation.ISamFamilyModel<T>,
    AiDotNet.Pruning.IStructuredSlimmingNetwork<T>
{
    private readonly SlimSAMOptions _options;
    private SamNetwork<T>? _network;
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

    /// <summary>SlimSAM's alternate slimming of its ViT (see <see cref="SamViTImageEncoder{T}.PruningGroups"/>), used when
    /// the builder prunes this model with a <c>PruningCompressionStrategy</c>: start from SAM ViT-B's widths
    /// (<see cref="SlimSAMOptions.EncoderDim"/> 768, <see cref="SlimSAMOptions.MlpDim"/> 3072) and SAM's weights. Each
    /// removal records the new widths in the options, so the model rebuilds at its pruned size.</summary>
    IReadOnlyList<AiDotNet.Pruning.ChannelGroup<T>> AiDotNet.Pruning.IStructuredSlimmingNetwork<T>.PruningGroups(int pruning, int prunings,
        AiDotNet.Pruning.StructuredPruningOptions options)
    {
        if (Network.ImageEncoder is not SamViTImageEncoder<T> encoder)
            throw new NotSupportedException("SlimSAM slims SAM's ViT encoder.");
        return encoder.PruningGroups(pruning, prunings, options, () =>
        {
            var (embedding, attention, mlp) = encoder.Widths;
            // The embedding and attention widths differ between the two prunings of the alternate schedule, and for
            // good when the embedding is not rounded to the head count: the options record both.
            _options.EncoderDim = embedding;
            _options.AttentionDim = attention == embedding ? null : attention;
            _options.MlpDim = mlp;
            _predictor = null;
        });
    }

    /// <summary>Creates a trainable SlimSAM.</summary>
    /// <param name="architecture">The architecture; its input height and width set the encoder's square size (1024 by
    /// default).</param>
    /// <param name="optimizer">The optimizer.</param>
    /// <param name="lossFunction">Reported by the base; training minimizes SAM's focal, dice and IoU losses.</param>
    /// <param name="options">Model options.</param>
    public SlimSAM(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        SlimSAMOptions? options = null)
        : base(architecture, optimizer, lossFunction ?? MaskLoss(options ??= new SlimSAMOptions()), 1)
    {
        _options = options ?? new SlimSAMOptions(); Options = _options;
        _options.Validate();
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 1024;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1024;
        InitializeLayers();
    }

    /// <summary>Creates an inference-only SlimSAM from an ONNX model.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="onnxModelPath">Path to the ONNX model.</param>
    /// <param name="options">Model options.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    public SlimSAM(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        SlimSAMOptions? options = null)
        : base(architecture, onnxModelPath, ValidatedClassCount(options ??= new SlimSAMOptions()))
    {
        _options = options ?? new SlimSAMOptions(); Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 1024;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1024;
    }

    // Validates the options while the base initializer runs, so invalid options fail before the ONNX session opens.
    private static int ValidatedClassCount(SlimSAMOptions options)
    {
        options.Validate();
        return 1;
    }

    /// <summary>The loss the base reports: SAM's focal and dice terms on mask logits.</summary>
    private static ILossFunction<T> MaskLoss(SlimSAMOptions options) => new CompositeLossWithLogits<T>(
        (new FocalLoss<T>(gamma: options.FocalGamma, alpha: options.FocalAlpha), options.MaskFocalWeight),
        (new DiceLoss<T>(), options.MaskDiceWeight));

    /// <summary>AdamW with the learning rate and weight decay of <see cref="SlimSAMOptions"/>.</summary>
    /// <remarks>The official scripts step Adam without clipping the gradient
    /// (https://github.com/czg1225/SlimSAM/blob/master/prune_distill_step1.py#L136 and
    /// https://github.com/czg1225/SlimSAM/blob/master/prune_distill_step2.py#L179), so the clip follows
    /// <see cref="SlimSAMOptions"/>' MaxGradNorm, 0 (off) by default.</remarks>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
        => new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                WeightDecay = _options.WeightDecay,
                EnableGradientClipping = _options.MaxGradNorm > 0,
                MaxGradientNorm = Math.Max(0.0, _options.MaxGradNorm),
            });

    /// <summary>
    /// The network's configuration: SAM's ViT with the pruned widths from the options, its encoder square sized to the architecture's longer side (rounded up to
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
            Encoder = SamEncoderKind.ViT,
            EncoderDim = BuildWidth(),
            EncoderDepth = o.EncoderDepth,
            EncoderHeads = o.EncoderHeads,
            EncoderMlpDim = o.MlpDim,
            WindowSize = o.WindowSize,
            GlobalAttention = (int[])o.GlobalAttentionBlocks.Clone(),
        };
    }

    /// <summary>The width the ViT is built at before it is narrowed to its embedding and attention widths: the shared
    /// width when they are equal, otherwise the narrowest multiple of the head count covering both.</summary>
    private int BuildWidth()
    {
        var o = _options;
        int attention = o.AttentionDim ?? o.EncoderDim, heads = o.EncoderHeads;
        if (attention == o.EncoderDim) return o.EncoderDim;
        return heads * Math.Max((o.EncoderDim + heads - 1) / heads, attention / heads);
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("SlimSAM builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new SamNetwork<T>(Engine, layers, Configuration());
        int seed = _options.Seed ?? 42;
        _network.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
        if (_options.AttentionDim is int attention && attention != _options.EncoderDim)
            ((SamViTImageEncoder<T>)_network.ImageEncoder).NarrowTo(_options.EncoderDim, attention);
        _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.Count;
    }

    /// <summary>Loads an official SlimSAM checkpoint's state dict (<c>image_encoder.</c>, <c>prompt_encoder.</c> and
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
            { "ModelName", "SlimSAM" },
            { "InputHeight", _height },
            { "InputWidth", _width },
            { "UseNativeMode", _useNativeMode },
            { "NumLayers", Layers.Count },
        },
        ModelDataProvider = () => SerializeForMetadata()
    };
}
