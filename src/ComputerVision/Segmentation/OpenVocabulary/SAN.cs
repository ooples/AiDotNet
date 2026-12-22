using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.VisionLanguage.Interfaces;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>
/// SAN: Side Adapter Network for open-vocabulary semantic segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Open-vocabulary semantic segmentation. Segmenting novel categories from text descriptions.
///
/// Common use cases:
/// - Open-vocabulary semantic segmentation
/// - Segmenting novel categories from text descriptions
/// - Zero-shot segmentation
/// - Language-guided scene understanding
/// </para>
/// <para>
/// <b>Architecture</b> (MendelXu/SAN, <c>san_clip_vit_res4_coco.yaml</c>): a frozen CLIP ViT-B/16 sees the image at half
/// resolution; its outputs after <c>ln_pre</c> and after blocks 3, 6 and 9 are fused into a side adapter ViT (width 240,
/// 8 blocks, 100 mask queries) that runs on the full image. The adapter's last two blocks are decoded by MLPs into mask
/// proposals and per-head attention biases. CLIP's last three blocks then rerun with 100 [SOS] tokens that attend to the
/// image only through those biases; each [SOS] token's CLIP embedding is classified against the class text embeddings
/// (averaged over ViLD's 14 prompt templates) and a learned background embedding. Predict returns
/// <c>sum_q softmax(class_q) * sigmoid(mask_q)</c> per class, at the input's size.
/// </para>
/// <para>
/// <b>Training</b> follows the paper: without a loss function, Mask2Former's set-prediction loss (Hungarian matching;
/// class weight 2, mask BCE 5, Dice 5, no-object 0.1) on both decoded adapter outputs, with CLIP frozen except its
/// positional embedding. Differences from the reference: the mask loss is computed densely at the mask resolution
/// (the reference samples 112 x 112 points by uncertainty), images are resized to the network size rather than padded to
/// a multiple of 32, pixel normalization is left to the caller, and the text tower is the supplied
/// <see cref="ITextEncoder{T}"/>.
/// </para>
/// <para>
/// <b>ONNX mode:</b> the graph must output pixel embeddings <c>[B, D, H, W]</c>, which are scored against the class
/// text embeddings (cosine over the temperature).
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a SAN model for open-vocabulary semantic segmentation
/// // Any CLIP-style ITextEncoder supplies the text embeddings, e.g. a CLIP model from VisionLanguage.Encoders.
/// // a CLIP-style model (OpenCLIP implements both ITextEncoder and IVisualEncoder)
/// var clipModel = new OpenCLIP&lt;double&gt;(new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512));
/// ITextEncoder&lt;double&gt; textEncoder = clipModel;
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 150);
/// var model = new SAN&lt;double&gt;(architecture, textEncoder);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new SAN&lt;double&gt;(architecture, textEncoder,
///     options: new SANOptions { NumClasses = 150, NumQueries = 100, SideAdapterDepth = 8 });
///
/// // Or load a pre-trained ONNX model for zero-shot segmentation
/// var onnxModel = new SAN&lt;double&gt;(architecture, "san.onnx", textEncoder, options: null);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, WeightDecay = 1e-4,
                Source = "MendelXu/SAN san/config.py: AdamW at 1e-4 with weight decay 1e-4, a poly schedule and full-model gradient clipping at 0.01.")]
[ResearchPaper("Side Adapter Network for Open-Vocabulary Semantic Segmentation", "https://arxiv.org/abs/2302.12242", Year = 2023, Authors = "Xu et al.")]
public partial class SAN<T> : Common.OpenVocabSegmentationBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly SANOptions _options;
    // The paper's objective is selected by its marker loss, which a clone carries over with the loss function.
    private bool _usesSetPredictionLoss => LossFunction is OpenVocabularyPaperLoss<T>;
    private SanNetwork<T>? _network;
    private PromptEnsemble<T>? _prompts;

    internal bool UseNativeMode => _useNativeMode;

    /// <summary>The native network.</summary>
    internal SanNetwork<T> Network => _network ?? throw new InvalidOperationException("SAN has no native network in ONNX mode.");

    /// <summary>Loads the native network from a PyTorch state dict of the official implementation (the checkpoint's own
    /// tensor names; see the network's <c>LoadTorchWeights</c>).</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    /// <summary>
    /// Initializes SAN in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions (640 x 640 when unset).</param>
    /// <param name="textEncoder">CLIP text encoder; the CLIP image projection maps to its TextEmbeddingDimension.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW at 1e-4, weight decay 1e-4, clipping 0.01).</param>
    /// <param name="lossFunction">Loss function on Predict's output, or null for SAN's set-prediction loss.</param>
    /// <param name="options">Optional model options.</param>
    public SAN(NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        SANOptions? options = null)
        : base(architecture, optimizer, lossFunction ?? PaperLossFor(options ??= new SANOptions()), textEncoder, Validated(options ??= new SANOptions()))
    {
        _options = options; Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 640;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 640;
        InitializeLayers();
        SetBaseTrainOptimizer(Optimizer);
    }

    /// <summary>
    /// Initializes SAN in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="textEncoder">CLIP text encoder whose embeddings the ONNX pixel embeddings are scored against.</param>
    /// <param name="options">Model options, or <c>null</c> for the defaults.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public SAN(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ITextEncoder<T> textEncoder,
        SANOptions? options)
        : base(architecture, onnxModelPath, textEncoder, Validated(options ??= new SANOptions()), maxCategories: 256, maxPromptLength: 77)
    {
        _options = options; Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 640;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 640;
        InitializeLayers();
    }

    private static ILossFunction<T> PaperLossFor(SANOptions options)
        => new OpenVocabularyPaperLoss<T>(options.NumClasses, options.IgnoreIndex, outputsScores: true);

    private static SANOptions Validated(SANOptions options)
    {
        options.Validate();
        return options;
    }

    /// <summary>SAN's AdamW (lr 1e-4, weight decay 1e-4, gradient clipping 0.01).</summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
        => new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = 1e-4,
                WeightDecay = 1e-4,
                UseAdaptiveLearningRate = false,
                UseAdaptiveBetas = false,
                UseAMSGrad = false,
                EnableGradientClipping = true,
                MaxGradientNorm = 0.01,
            });

    /// <summary>The network configuration <paramref name="options"/> select for <paramref name="height"/> x
    /// <paramref name="width"/> images and text embeddings of width <paramref name="textDim"/>.</summary>
    internal static SanConfiguration BuildConfiguration(SANOptions options, int textDim, int height, int width)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        // The reference pads to a multiple of 32 (SIZE_DIVISIBILITY); the side patches must tile it too.
        int multiple = Lcm(32, options.SideAdapterPatchSize);
        int RoundUp(int v) => (Math.Max(v, multiple) + multiple - 1) / multiple * multiple;
        int f = options.FeatureLastLayer, depth = options.SideAdapterDepth;
        return new SanConfiguration
        {
            Clip = new ClipVisionTransformerConfiguration
            {
                PatchSize = options.ClipPatchSize,
                Width = options.ClipWidth,
                Layers = options.ClipLayers,
                Heads = options.ClipHeads,
                OutputDim = textDim,
                PositionGrid = options.ClipPretrainingImageSize / options.ClipPatchSize,
            },
            FeatureLastLayer = f,
            ClipResolution = options.ClipResolutionScale,
            SideWidth = options.SideAdapterWidth,
            SideDepth = depth,
            SideHeads = options.SideAdapterHeads,
            SidePatchSize = options.SideAdapterPatchSize,
            ImageHeight = RoundUp(height),
            ImageWidth = RoundUp(width),
            Queries = options.NumQueries,
            // FUSION_MAP "0->0", "3->1", "6->2", "9->3": CLIP outputs at 0, F/3, 2F/3 and F into side blocks 0 to 3.
            FusionMap = Enumerable.Range(0, 4).Select(i => ((int)Math.Round(i * f / 3.0), i)).ToArray(),
            // DEEP_SUPERVISION_IDXS [7, 8]: the last two side blocks.
            DeepSupervision = new[] { depth - 1, depth },
            DecoderChannels = options.MaskDecoderChannels,
            DecoderLayers = 3,
        };
    }

    private static int Lcm(int a, int b)
    {
        int x = a, y = b;
        while (y != 0) (x, y) = (y, x % y);
        return a / x * b;
    }

    /// <summary>The parameters of the network <paramref name="options"/> build (CLIP tower, side adapter, decoder,
    /// background embedding); 94,412,722 for the paper's configuration with 512-wide text embeddings.</summary>
    internal static long AnalyticParameterCount(SANOptions options, int textDim, int height, int width)
    {
        var c = BuildConfiguration(options, textDim, height, width);
        return ClipVisionTransformer<T>.ParameterCount(c.Clip) + SanNetwork<T>.AdapterParameterCount(c, textDim);
    }

    /// <summary>The native network encodes the names with its prompt templates; only an ONNX export's pixel embeddings
    /// are scored against the plain name embeddings.</summary>
    internal override bool ScoresPixelEmbeddings => !_useNativeMode;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? Forward(input) : ClassifyPixels(PredictOnnx(input));

    /// <inheritdoc/>
    internal override bool OutputsProbabilities => _useNativeMode;

    /// <inheritdoc/>
    /// <remarks>Per-class probabilities <c>[B, K, H, W]</c> at the input's size: <c>sum_q softmax(class_q)[k] *
    /// sigmoid(mask_q)</c> (SAN's <c>semantic_inference</c>).</remarks>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        int height = input.Shape[2], width = input.Shape[3];
        var outputs = Network.Forward(ToNetworkSize(input), ClassText(), _logitScale, all: false);
        var (masks, classLogits) = outputs[outputs.Count - 1];
        var output = SemanticInference(masks, classLogits, height, width);
        return hasBatch ? output : RemoveBatchDimension(output);
    }

    private Tensor<T> ToNetworkSize(Tensor<T> images)
    {
        var c = Network.Configuration;
        return images.Shape[2] == c.ImageHeight && images.Shape[3] == c.ImageWidth
            ? images
            : Engine.Interpolate(images, new[] { c.ImageHeight, c.ImageWidth }, InterpolateMode.Bilinear, false);
    }

    /// <summary>
    /// The last decoded output's class logits <c>[B, Q, K + 1]</c> for the active class names: CLIP-space cosines between
    /// the normalized query embeddings and the normalized class (and background) rows, scaled by <c>1 / Temperature</c>.
    /// </summary>
    internal Tensor<T> ClassLogits(Tensor<T> images)
    {
        var outputs = Network.Forward(ToNetworkSize(images), ClassText(), _logitScale, all: false);
        return outputs[outputs.Count - 1].ClassLogits;
    }

    private Tensor<T> ClassText()
    {
        _prompts ??= new PromptEnsemble<T>(_textEncoder, PromptEnsemble<T>.VildTemplates);
        return _prompts.Averaged(ActiveClassNames);
    }

    private Tensor<T> SemanticInference(Tensor<T> masks, Tensor<T> classLogits, int height, int width)
    {
        int b = masks.Shape[0], q = masks.Shape[1], k = classLogits.Shape[2] - 1;
        var probabilities = Engine.TensorNarrow(Engine.Softmax(classLogits, 2), 2, 0, k);                   // [B, Q, K]
        var maskProbabilities = Engine.TensorSigmoid(OpenVocabOps.Resize(masks, height, width));            // [B, Q, H, W]
        var semantic = Engine.BatchMatMul(Engine.TensorPermute(probabilities, new[] { 0, 2, 1 }),
            Engine.Reshape(maskProbabilities, new[] { b, q, height * width }));
        return Engine.Reshape(semantic, new[] { b, k, height, width });
    }

    /// <summary>The native output already has the input's resolution; an ONNX export's is resampled.</summary>
    private protected override bool ResamplesToInputResolution => !_useNativeMode;

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc/>
    public override Tensor<T> ForwardGpu(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    /// <summary>
    /// Trains with SAN's set-prediction loss when no loss function was given to the constructor.
    /// </summary>
    /// <remarks>
    /// The target is a class-index map <c>[B, H, W]</c> or class scores <c>[B, K, H, W]</c>; every class present in an
    /// image is one ground-truth segment (pixels labelled <c>IgnoreIndex</c> belong to none). Both decoded side-adapter
    /// outputs are matched and supervised with Mask2Former's loss.
    /// </remarks>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
    {
        if (!_usesSetPredictionLoss) return false;
        if (!_useNativeMode) throw new NotSupportedException("Training is not supported in ONNX inference mode.");
        TrainWithCustomObjective(input, expected, SetPredictionLoss);
        return true;
    }

    /// <summary>SAN's training loss of one batch, recomputed from the input.</summary>
    internal Tensor<T> SetPredictionLoss(Tensor<T> input, Tensor<T> expected)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (expected is null) throw new ArgumentNullException(nameof(expected));
        var batched = input.Rank == 4 ? input : AddBatchDimension(input);
        int b = batched.Shape[0];
        var labels = OpenVocabOps.ClassIndexMap(expected, b, _numClasses);
        var outputs = Network.Forward(ToNetworkSize(batched), ClassText(), _logitScale, all: true);
        int mh = outputs[0].Masks.Shape[2], mw = outputs[0].Masks.Shape[3];
        var segments = OpenVocabOps.SegmentsOf(labels, _numClasses, _options.IgnoreIndex, mh, mw);
        Tensor<T>? total = null;
        foreach (var (masks, classLogits) in outputs)
        {
            var term = Common.MaskSetPredictionLoss.Mask2Former(classLogits,
                Engine.Reshape(masks, new[] { b, masks.Shape[1], mh * mw }), segments);
            total = total is null ? term : Engine.TensorAdd(total, term);
        }
        return total ?? throw new InvalidOperationException("SAN decoded no side-adapter output.");
    }

    /// <inheritdoc/>
    /// <remarks>SAN freezes CLIP except its positional embedding (<c>FROZEN_EXCLUDE: ["positional_embedding"]</c>).</remarks>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
    {
        if (_network is null) return parameters;
        var frozenLayers = _network.Clip.AllLayers().Where(l => !ReferenceEquals(l, _network.Clip.PositionalEmbedding));
        var frozen = new HashSet<Tensor<T>>(
            Training.TapeTrainingStep<T>.CollectParameters(frozenLayers.Cast<ILayer<T>>().ToList(), -1),
            Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        return parameters.Where(p => !frozen.Contains(p)).ToList();
    }

    /// <inheritdoc/>
    /// <remarks>The frozen CLIP layers (all but its positional embedding) are declared frozen.</remarks>
    protected override AiDotNet.Models.Parameters.ParameterSlotRole ResolveLayerParameterRole(int layerIndex, AiDotNet.Models.Parameters.ParameterSlotRole declared)
    {
        if (declared != AiDotNet.Models.Parameters.ParameterSlotRole.Trainable || _network is null) return declared;
        var layer = Layers[layerIndex];
        return !ReferenceEquals(layer, _network.Clip.PositionalEmbedding) && _network.Clip.AllLayers().Any(l => ReferenceEquals(l, layer))
            ? AiDotNet.Models.Parameters.ParameterSlotRole.Frozen
            : declared;
    }

    /// <inheritdoc/>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
    {
        var (preparedInput, preparedTarget) = base.PrepareTrainingPair(input, target, draw);
        if (preparedTarget is not null && preparedTarget.Rank == 2 && preparedInput.Rank == 4 && preparedInput.Shape[0] == 1)
            preparedTarget = Engine.Reshape(preparedTarget, new[] { 1, preparedTarget.Shape[0], preparedTarget.Shape[1] });
        return (preparedInput, preparedTarget);
    }

    /// <summary>
    /// SAN's set-prediction loss matches queries to segments by the Hungarian algorithm on the host and builds the ground-truth segments from the target on the host, which a compiled training plan would replay as constants, so this model trains on the eager tape.
    /// </summary>
    protected override bool SupportsFusedCompiledTraining => false;

    /// <inheritdoc />
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    /// <inheritdoc />
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc />
    /// <remarks>The objective a training step minimizes: the paper's loss, or the configured loss on Predict's output.</remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        if (!(_useNativeMode && _usesSetPredictionLoss)) return EvaluateTrainingObjective(input, target);
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return SetPredictionLoss(input, target)[0];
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

    /// <summary>
    /// Builds SAN's network (CLIP tower, side adapter, mask decoder, background embedding) in native mode.
    /// </summary>
    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("SAN builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        var factory = new OpenVocabLayerFactory<T>(Engine, layers, Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        _network = new SanNetwork<T>(factory, BuildConfiguration(_options, TextEmbeddingDimension, _height, _width), TextEmbeddingDimension);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.IndexOf(_network.SidePatchEmbedding);
    }

    /// <summary>
    /// Collects metadata describing this model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "SAN" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };
}
