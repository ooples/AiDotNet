using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.VisionLanguage.Interfaces;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>
/// Open-Vocabulary SAM: SAM with text-based open-vocabulary recognition.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Text-prompted SAM segmentation. Open-vocabulary interactive segmentation.
///
/// Common use cases:
/// - Text-prompted SAM segmentation
/// - Open-vocabulary interactive segmentation
/// - Large-vocabulary object segmentation
/// - Combining SAM masks with CLIP recognition
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - SAM encoder-decoder with CLIP text alignment
/// - Supports 20,000+ categories via open vocabulary
/// - Interactive segmentation with automatic class labels
/// - Region-level CLIP feature extraction for classification
/// </para>
/// <para>
/// <b>Reference:</b> Yuan et al., "Open-Vocabulary SAM: Segment and Recognize Twenty-thousand Classes Interactively", ECCV 2024.
/// </para>
/// <para>
/// <b>Architecture</b> (HarborYuan/ovsam, <c>ovsam_coco_rn50x16_point.py</c>): a frozen CLIP RN50x16 image tower; the
/// SAM2CLIP adapter (patch embeddings of the four CLIP stages at stride 16, a level encoding, five SAM ViT-H-width blocks and
/// SAM's neck) that stands in for SAM ViT-H's image encoder; SAM ViT-H's prompt encoder; SAM's two-way mask decoder with a
/// label token in place of the IoU token and a single mask token; and the CLIP2SAM recognition head (an FPN on the CLIP
/// stages, RoIAlign of the mask's box, a 1×1 projection to the CLIP embedding). Recognition fuses that embedding with
/// CLIP's own attention-pooled embedding of the prompt box (the reference's geometric ensemble), scoring both against the
/// text encoder's class-name embeddings. The defaults give the paper's configuration (304,046,908 parameters at
/// 1024×1024). <see cref="NeuralNetworks.NeuralNetworkBase{T}.Predict"/> prompts each image with its whole-image box and
/// returns per-class log scores <c>log(p(class) · sigmoid(mask))</c> at the image's size.
/// /// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an OpenVocabSAM model for text-prompted interactive segmentation
/// // Any CLIP-style ITextEncoder supplies the text embeddings, e.g. a CLIP model from VisionLanguage.Encoders.
/// // a CLIP-style model (OpenCLIP implements both ITextEncoder and IVisualEncoder)
/// var clipModel = new OpenCLIP&lt;double&gt;(new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512));
/// ITextEncoder&lt;double&gt; textEncoder = clipModel;
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.BinaryClassification,
///     inputHeight: 1024, inputWidth: 1024, inputDepth: 3, outputSize: 1);
/// var model = new OpenVocabSAM&lt;double&gt;(architecture, textEncoder);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new OpenVocabSAM&lt;double&gt;(architecture, textEncoder,
///     options: new OpenVocabSAMOptions { NumClasses = 1, DropRate = 0 });
///
/// // Or load a pre-trained ONNX model for 20,000+ category segmentation
/// var onnxModel = new OpenVocabSAM&lt;double&gt;(architecture, "openvocabsam.onnx", textEncoder, options: null);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Open-Vocabulary SAM: Segment and Recognize Twenty-thousand Classes Interactively", "https://arxiv.org/abs/2401.02955", Year = 2024, Authors = "Yuan et al.")]
[PaperOptimizer(OptimizerKind.AdamW, WeightDecay = 1e-4,
                Source = "Yuan et al. 2024, Sec. 4: the optimizer is AdamW with a weight decay of "
                        + "0.0001. The paper states no learning rate in its training description, so "
                        + "none is declared.")]
public partial class OpenVocabSAM<T> : Common.OpenVocabSegmentationBase<T>
{
    private readonly OpenVocabSAMOptions _options;

    #region Fields
    // Only OpenVocabSAM's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from OpenVocabSegmentationBase -> SegmentationModelBase.
    private const int MaxCategoriesSupported = 20000;
    private OvSamNetwork<T>? _network;
    #endregion

    #region Properties
    // SupportsTraining, NumClasses, InputHeight, InputWidth, IsOnnxMode, Segment, MaxCategories
    // (20000, passed to the base) and MaxPromptLength (77) are all supplied by the base.
    internal bool UseNativeMode => _useNativeMode;

    /// <summary>The paper's network (native mode).</summary>
    internal OvSamNetwork<T> Network => _network ?? throw new InvalidOperationException("Open-Vocabulary SAM has no native network in ONNX mode.");
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes Open-Vocabulary SAM in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">The CLIP text encoder whose class-name embeddings classify the masks; its embedding width
    /// is the CLIP joint embedding (768 for RN50x16).</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function (default: CrossEntropyLoss).</param>
    /// <param name="options">Optional model options.</param>
    public OpenVocabSAM(NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        OpenVocabSAMOptions? options = null)
        // `optimizer` is passed straight through - INCLUDING null. The base resolves the default
        // lazily via CreateDefaultOptimizer().
        : base(architecture, optimizer, lossFunction, textEncoder, options ??= new OpenVocabSAMOptions(), MaxCategoriesSupported)
    {
        _options = options; Options = _options;
        // Open-Vocabulary SAM defaults to 1024x1024, not the base's 512x512, so the fallback stays.
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 1024;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1024;
        ValidateOptions(_options);
        InitializeLayers();
    }

    /// <summary>
    /// Initializes Open-Vocabulary SAM in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="textEncoder">The CLIP text encoder whose class-name embeddings classify the exported embeddings.</param>
    /// <param name="options">Optional model options.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    public OpenVocabSAM(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ITextEncoder<T> textEncoder,
        OpenVocabSAMOptions? options)
        : base(architecture, onnxModelPath, textEncoder, options ??= new OpenVocabSAMOptions(), MaxCategoriesSupported, maxPromptLength: 77)
    {
        _options = options; Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 1024;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1024;
        ValidateOptions(_options);
        InitializeLayers();
    }
    #endregion

    #region Public Methods
    /// <summary>Runs the native network, or the ONNX model followed by text classification of its pixel embeddings.</summary>
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? Forward(input) : ClassifyPixels(PredictOnnx(input));

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => _useNativeMode ? Forward(input) : base.ForwardForTraining(input);

    /// <inheritdoc/>
    /// <remarks>Open-Vocabulary SAM keeps its CLIP backbone frozen (<c>frozen_stages</c>, the backbone in evaluation
    /// mode): its parameters are not handed to the optimizer, so neither gradients nor weight decay change them.</remarks>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
        => WithoutFrozenParameters(parameters);

    /// <inheritdoc/>
    /// <remarks>The CLIP backbone's layers are declared frozen.</remarks>
    protected override AiDotNet.Models.Parameters.ParameterSlotRole ResolveLayerParameterRole(int layerIndex, AiDotNet.Models.Parameters.ParameterSlotRole declared)
        => FrozenLayerRole(layerIndex, declared);

    /// <summary>The frozen CLIP backbone (ResNet and attention pool).</summary>
    private protected override IEnumerable<LayerBase<T>>? FrozenLayers() => _network?.Encoder.ClipLayers();

    /// <inheritdoc/>
    public override Tensor<T> ForwardGpu(Tensor<T> input) => _useNativeMode ? Forward(input) : base.ForwardGpu(input);
    #endregion

    #region Private Methods
    /// <summary>The SAM configuration the options select: the OVSAM encoder, SAM ViT-H's prompt encoder and the
    /// single-mask, label-token decoder.</summary>
    internal SamConfiguration BuildConfiguration()
    {
        int side = (Math.Max(Math.Max(_height, _width), 32) + 31) / 32 * 32;
        return new SamConfiguration
        {
            ImageSize = side,
            Channels = _channels,
            EncoderDim = _options.NeckEmbeddingDimension,
            EncoderDepth = 5,
            EncoderHeads = 16,
            WindowSize = 14,
            GlobalAttention = new[] { 4 },
            OutChannels = _options.DecoderDimension,
            MultimaskOutputs = 0,
            IouPrediction = false,
            Encoder = SamEncoderKind.OvSamClip,
            OvSam = new OvSamEncoderConfiguration
            {
                ClipWidth = _options.ChannelDimensions[0] / 4,
                ClipLayers = (int[])_options.StageDepths.Clone(),
                EmbedDim = TextEmbeddingDimension,
                FpnChannels = _options.DecoderDimension,
            },
        };
    }

    /// <summary>
    /// Per-class log scores <c>[B, K, H, W]</c> (or <c>[K, H, W]</c>): each image is prompted with its whole-image box,
    /// its mask is recognized by the CLIP2SAM query embedding and CLIP's own embedding of the box, fused by the
    /// reference's geometric ensemble, and spread over the mask as <c>log(p(class) · sigmoid(mask) + 1e-8)</c>.
    /// </summary>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        var x = hasBatch ? input : AddBatchDimension(input);
        int b = x.Shape[0], h = x.Shape[2], w = x.Shape[3];
        var (masks, query, clip, valid) = Network.Forward(x);
        int classes = Logits(query).Shape[1];
        Tensor<T> LogProbabilities(Tensor<T> logits)
            => Engine.TensorLogSoftmax(Engine.TensorConcatenate(new[] { logits, new Tensor<T>(new[] { b, 1 }) }, 1), axis: -1);
        var q = LogProbabilities(Logits(query));
        var c = LogProbabilities(Logits(clip));
        // q^(1-beta) c^beta: beta = 0.9 for the classes ("unseen" without a base/novel split), alpha = 0.1 for the
        // background, both 0 when the mask covers no CLIP cell.
        var betaValues = new double[b * (classes + 1)];
        for (int i = 0; i < b; i++)
            if (valid[i])
                for (int k = 0; k <= classes; k++) betaValues[i * (classes + 1) + k] = k < classes ? 0.9 : 0.1;
        var beta = new Tensor<double>(betaValues, new[] { b, classes + 1 }).Cast<T>();
        var ensemble = Engine.TensorAdd(q, Engine.TensorMultiply(beta, Engine.TensorSubtract(c, q)));
        var classProbabilities = Engine.Reshape(
            Engine.TensorSlice(Engine.Softmax(ensemble, axis: 1), new[] { 0, 0 }, new[] { b, classes }), new[] { b, 1, classes });
        var maskProbabilities = Engine.Reshape(Engine.Sigmoid(masks), new[] { b, 1, h * w });
        var scores = Common.MaskClassificationOps.SemanticLogScores(classProbabilities, maskProbabilities, h, w);
        return hasBatch ? scores : RemoveBatchDimension(scores);
    }

    /// <summary>The class-name logits <c>[B, K]</c> of embeddings <c>[B, E]</c>: cosine similarity to the text encoder's
    /// embeddings over the temperature (the default is the reference's exp(-4.6052), a scale of about 100.003).</summary>
    private Tensor<T> Logits(Tensor<T> embeddings)
    {
        int b = embeddings.Shape[0], e = embeddings.Shape[1];
        var logits = ClassifyPixels(Engine.Reshape(embeddings, new[] { b, e, 1, 1 }));
        return Engine.Reshape(logits, new[] { b, logits.Shape[1] });
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        bool hasBatch = input.Rank == 4; if (!hasBatch) input = AddBatchDimension(input);
        var inputData = new float[input.Length];
        NumOps.ToFloatSpan(input.Data.Span.Slice(0, input.Length), inputData);
        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "images";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) };
        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();
        var outputData = new T[outputTensor.Length];
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span, outputData);
        var result = new Tensor<T>(outputTensor.Dimensions.ToArray(), new Vector<T>(outputData));
        if (!hasBatch) result = RemoveBatchDimension(result); return result;
    }

    /// <inheritdoc />
    /// <remarks>Every layer is sized at construction and <see cref="NeuralNetworkBase{T}.Layers"/> is not a chain.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => _useNativeMode ? ObservedLayerActivations(input) : new Dictionary<string, Tensor<T>>();

    /// <inheritdoc />
    protected override bool SupportsFusedCompiledTraining => false;

    /// <inheritdoc />
    /// <remarks>The native forward returns <c>log(p(class) · sigmoid(mask) + 1e-8)</c>; an ONNX export's raw logits are
    /// scored as logits.</remarks>
    internal override bool OutputsLogProbabilities => _useNativeMode;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        SamNetwork<T>.DeclareFourierMatrix(state, () => _network?.Sam);
        // SAM2CLIP's pos_embed is a buffer, not a layer parameter: saved with the model like the Fourier matrix.
        state.DeclareDoubleVector("OvSam.NeckPositions",
            () => _network?.Encoder.NeckPositions(),
            value =>
            {
                if (value is null) return;
                var network = _network ?? throw new InvalidOperationException(
                    "The saved model has a native Open-Vocabulary SAM network but this instance has none; build it with the native constructor.");
                network.Encoder.SetNeckPositions(value);
            });
    }
    #endregion

    #region Abstract Implementation
    /// <summary>
    /// Builds the paper's network in native mode; ONNX mode has no layers.
    /// </summary>
    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("Open-Vocabulary SAM builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new OvSamNetwork<T>(Engine, layers, BuildConfiguration());
        _network.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.IndexOf(_network.Sam.NotAPoint);
    }

    /// <summary>
    /// Collects metadata describing this model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "OpenVocabSAM" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };

    /// <summary>Creates the paper's AdamW (weight decay 1e-4).</summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer() => PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    WeightDecay = _options.WeightDecay,
                    UseAdaptiveLearningRate = false,
                }
            ));

    private static void ValidateOptions(OpenVocabSAMOptions options)
    {
        if (options.ChannelDimensions is null || options.ChannelDimensions.Length != 4)
            throw new ArgumentException("The CLIP ResNet has four stages, so four channel dimensions are required.", nameof(options));
        if (options.StageDepths is null || options.StageDepths.Length != 4)
            throw new ArgumentException("StageDepths must contain one value per CLIP stage.", nameof(options));
        if (options.ChannelDimensions.Any(d => d <= 0) || options.StageDepths.Any(d => d <= 0))
            throw new ArgumentOutOfRangeException(nameof(options), "Encoder channel dimensions and stage depths must be positive.");
        int width = options.ChannelDimensions[0] / 4;
        if (width < 2 || width % 2 != 0 || Enumerable.Range(0, 4).Any(i => options.ChannelDimensions[i] != 4 * width << i))
            throw new ArgumentException("The CLIP ResNet's stages are 4·w, 8·w, 16·w and 32·w channels wide for an even base width w.", nameof(options));
        if (options.NeckEmbeddingDimension <= 0 || options.DecoderDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "Neck and decoder dimensions must be positive.");
        if (options.NeckEmbeddingDimension % 16 != 0)
            throw new ArgumentException("The SAM2CLIP neck has 16 heads, so its width must divide by 16.", nameof(options));
        if (options.DecoderDimension % 16 != 0)
            throw new ArgumentException("SAM's decoder has 8 heads, and its cross-attention projects to half its width before "
                + "splitting across them, so its width must divide by 16.", nameof(options));
        if (options.LearningRate <= 0 || double.IsNaN(options.LearningRate) || double.IsInfinity(options.LearningRate))
            throw new ArgumentOutOfRangeException(nameof(options), "LearningRate must be finite and positive.");
        if (options.WeightDecay < 0 || double.IsNaN(options.WeightDecay) || double.IsInfinity(options.WeightDecay))
            throw new ArgumentOutOfRangeException(nameof(options), "WeightDecay must be finite and non-negative.");
    }

    // Dispose is inherited: SegmentationModelBase already disposes _onnxSession and flips _disposed,
    // and OpenVocabSAM owns no other unmanaged resource.
    #endregion

    // SegmentWithText and SegmentWithPrompt come from OpenVocabSegmentationBase: they swap the class-name embeddings
    // ClassifyPixels scores against for the given names.
}
