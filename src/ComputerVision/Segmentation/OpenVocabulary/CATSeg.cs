using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.VisionLanguage.Interfaces;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>
/// CAT-Seg: Cost Aggregation for open-vocabulary semantic segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Open-vocabulary segmentation via cost aggregation. Novel category recognition.
///
/// Common use cases:
/// - Open-vocabulary segmentation via cost aggregation
/// - Novel category recognition
/// - Cross-dataset segmentation
/// - Language-driven pixel classification
/// </para>
/// <para>
/// <b>Architecture</b> (KU-CVLAB/CAT-Seg, <c>configs/vitb_384.yaml</c>): the image is resized to 384 x 384 for a CLIP
/// ViT-B/16 whose last block yields dense patch embeddings (its value path); their cosine with every class's text
/// embedding (prompt "A photo of a {} in the scene") is the cost volume. A 7 x 7 convolution embeds it to 128 channels per
/// class; two aggregator layers each run spatial aggregation (two Swin blocks, window 12, guided by CLIP's projected
/// embeddings) and class aggregation (linear attention across classes, guided by the text, padded to 256 classes); two
/// upsampling stages guided by CLIP's blocks 3 and 7 and a 3 x 3 head give one logit map per class, resized to the
/// input. Predict returns those logits; each name is read through its own sigmoid.
/// </para>
/// <para>
/// <b>Training</b> follows the paper: without a loss function, binary cross-entropy of every class's logits against the
/// one-hot target (ignored pixels have an all-zero row), with CLIP frozen except its attention query and value weights
/// and positional embedding. Differences from the reference: the text tower is the supplied
/// <see cref="ITextEncoder{T}"/> (the reference also fine-tunes CLIP's text attention), one learning rate covers every
/// parameter (the reference uses 0.01x for CLIP), and pixel normalization is left to the caller.
/// </para>
/// <para>
/// <b>ONNX mode:</b> the graph must output pixel embeddings <c>[B, D, H, W]</c>, which are scored against the class
/// text embeddings (cosine over the temperature).
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a CAT-Seg model for open-vocabulary semantic segmentation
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
/// var model = new CATSeg&lt;double&gt;(architecture, textEncoder);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new CATSeg&lt;double&gt;(architecture, textEncoder,
///     options: new CATSegOptions { NumClasses = 150, ClipResolution = 384, HiddenDim = 128 });
///
/// // Or load a pre-trained ONNX model for novel category recognition
/// var onnxModel = new CATSeg&lt;double&gt;(architecture, "catseg.onnx", textEncoder, options: null);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("CAT-Seg: Cost Aggregation for Open-Vocabulary Semantic Segmentation", "https://arxiv.org/abs/2303.11797", Year = 2024, Authors = "Cho et al.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-4, WeightDecay = 1e-4,
                Source = "Cho et al. 2024: AdamW at a learning rate of 2e-4 for the model and 2e-6 for the CLIP backbone, with weight decay 1e-4. The backbone rate is not applied here because this model builds one optimizer over all parameters; applying two would need per-parameter-group rates.")]
public partial class CATSeg<T> : Common.OpenVocabSegmentationBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly CATSegOptions _options;
    // The paper's objective is selected by its marker loss, which a clone carries over with the loss function.
    private bool _usesPaperLoss => LossFunction is OpenVocabularyPaperLoss<T>;
    private CatSegNetwork<T>? _network;
    private PromptEnsemble<T>? _prompts;

    internal bool UseNativeMode => _useNativeMode;

    /// <summary>The native network.</summary>
    internal CatSegNetwork<T> Network => _network ?? throw new InvalidOperationException("CAT-Seg has no native network in ONNX mode.");

    /// <summary>Loads the native network from a PyTorch state dict of the official implementation (the checkpoint's own
    /// tensor names; see the network's <c>LoadTorchWeights</c>).</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    /// <summary>
    /// Initializes CAT-Seg in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions (640 x 640 when unset).</param>
    /// <param name="textEncoder">CLIP text encoder; the CLIP image projection maps to its TextEmbeddingDimension.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: the paper's AdamW).</param>
    /// <param name="lossFunction">Loss function on Predict's output, or null for the paper's training loss.</param>
    /// <param name="options">Optional model options.</param>
    public CATSeg(NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        CATSegOptions? options = null)
        : base(architecture, optimizer, lossFunction ?? PaperLossFor(options ??= new CATSegOptions()), textEncoder, Validated(options ??= new CATSegOptions()))
    {
        _options = options; Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 640;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 640;
        InitializeLayers();
        SetBaseTrainOptimizer(Optimizer);
    }

    /// <summary>
    /// Initializes CAT-Seg in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="textEncoder">CLIP text encoder whose embeddings the ONNX pixel embeddings are scored against.</param>
    /// <param name="options">Model options, or <c>null</c> for the defaults.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public CATSeg(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ITextEncoder<T> textEncoder,
        CATSegOptions? options)
        : base(architecture, onnxModelPath, textEncoder, Validated(options ??= new CATSegOptions()), maxCategories: 256, maxPromptLength: 77)
    {
        _options = options; Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 640;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 640;
        InitializeLayers();
    }

    private static ILossFunction<T> PaperLossFor(CATSegOptions options)
        => new OpenVocabularyPaperLoss<T>(options.NumClasses, options.IgnoreIndex, outputsScores: false);

    private static CATSegOptions Validated(CATSegOptions options)
    {
        options.Validate();
        return options;
    }

    /// <summary>
    /// CAT-Seg's default optimizer is AdamW configured from the model options (learning rate,
    /// weight decay and gradient-norm clipping).
    /// </summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
        => new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                WeightDecay = _options.WeightDecay,
                UseAdaptiveLearningRate = false,
                UseAdaptiveBetas = false,
                UseAMSGrad = false,
                EnableGradientClipping = _options.MaxGradientNorm > 0,
                MaxGradientNorm = _options.MaxGradientNorm
            });

    /// <summary>The network configuration <paramref name="options"/> select for text embeddings of width
    /// <paramref name="textDim"/>.</summary>
    internal static CatSegConfiguration BuildConfiguration(CATSegOptions options, int textDim)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        int layers = options.ClipLayers;
        return new CatSegConfiguration
        {
            Clip = new ClipVisionTransformerConfiguration
            {
                PatchSize = options.ClipPatchSize,
                Width = options.ClipWidth,
                Layers = layers,
                Heads = options.ClipHeads,
                OutputDim = textDim,
                PositionGrid = options.ClipPretrainingImageSize / options.ClipPatchSize,
            },
            ClipResolution = options.ClipResolution,
            // layer_indexes [3, 7] for ViT-B/16 (12 blocks) and [7, 15] for ViT-L/14 (24 blocks).
            GuidanceLayers = new[] { layers / 3 - 1, 2 * layers / 3 - 1 },
            Prompts = PromptEnsemble<T>.CatSegTemplates.Length,
            Hidden = options.HiddenDim,
            TextGuidance = options.GuidanceDim,
            AppearanceGuidance = options.GuidanceDim,
            DecoderDims = (int[])options.DecoderDims.Clone(),
            DecoderGuidanceDims = (int[])options.DecoderGuidanceDims.Clone(),
            DecoderGuidanceProjDims = (int[])options.DecoderGuidanceProjectionDims.Clone(),
            Layers = options.AggregatorLayers,
            Heads = options.AttentionHeads,
            Pooling = options.PoolingSize,
            Window = options.WindowSize,
            PadLength = options.ClassPaddingLength,
        };
    }

    /// <summary>The parameters of the network <paramref name="options"/> build (CLIP image tower, guidance upsamplers,
    /// aggregator); 90,861,281 for the paper's configuration with 512-wide text embeddings.</summary>
    internal static long AnalyticParameterCount(CATSegOptions options, int textDim)
    {
        var c = BuildConfiguration(options, textDim);
        return ClipVisionTransformer<T>.ParameterCount(c.Clip) + CatSegNetwork<T>.HeadParameterCount(c, textDim);
    }

    /// <inheritdoc/>
    /// <remarks>Per-class logits <c>[B, K, H, W]</c> at the input's size (bilinearly upsampled from stride 4 of the CLIP
    /// resolution).</remarks>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var logits = OpenVocabOps.Resize(Network.Forward(input, ClassText()), input.Shape[2], input.Shape[3]);
        return hasBatch ? logits : RemoveBatchDimension(logits);
    }

    /// <inheritdoc/>
    private protected override void OnNestedWeightsLoaded()
    {
        base.OnNestedWeightsLoaded();
        _prompts = null;
    }

    private Tensor<T> ClassText()
    {
        _prompts ??= new PromptEnsemble<T>(_textEncoder, PromptEnsemble<T>.CatSegTemplates);
        return _prompts.PerTemplate(ActiveClassNames);
    }

    /// <summary>
    /// Trains with CAT-Seg's per-class binary cross-entropy when no loss function was given to the constructor.
    /// </summary>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
    {
        if (!_usesPaperLoss) return false;
        if (!_useNativeMode) throw new NotSupportedException("Training is not supported in ONNX inference mode.");
        TrainWithCustomObjective(input, expected, PaperLoss);
        return true;
    }

    /// <inheritdoc />
    // The condition under which the rule above takes the step.
    private protected override bool LearningRuleTakesStep(Tensor<T> input, Tensor<T> expected)
        => _usesPaperLoss;

    /// <summary>CAT-Seg's loss of one batch: the stride-4 logits resized to the target and scored by BCE against its
    /// one-hot.</summary>
    internal Tensor<T> PaperLoss(Tensor<T> input, Tensor<T> expected)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (expected is null) throw new ArgumentNullException(nameof(expected));
        var batched = input.Rank == 4 ? input : AddBatchDimension(input);
        var labels = OpenVocabOps.ClassIndexMap(expected, batched.Shape[0], _numClasses);
        return OpenVocabOps.OneHotBinaryCrossEntropy(Network.Forward(batched, ClassText()), labels, _options.IgnoreIndex);
    }

    /// <inheritdoc/>
    /// <remarks>CAT-Seg fine-tunes CLIP's attention query and value weights and its positional embedding (<c>CLIP_FINETUNE: attention</c>); the rest of CLIP is frozen.</remarks>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
    {
        if (_network is null) return parameters;
        var network = _network;
        var frozen = new HashSet<Tensor<T>>(
            Training.TapeTrainingStep<T>.CollectParameters((network.Clip.AllLayers()).Cast<ILayer<T>>().ToList(), -1),
            Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        foreach (var kept in network.Clip.Blocks.SelectMany(b => new[] { b.Query.GetWeights(), b.Value.GetWeights() }).Concat(Training.TapeTrainingStep<T>.CollectParameters(new List<ILayer<T>> { network.Clip.PositionalEmbedding }, -1))) frozen.Remove(kept);
        return parameters.Where(p => !frozen.Contains(p)).ToList();
    }

    /// <summary>The native network encodes the names with its prompt templates; only an ONNX export's pixel embeddings
    /// are scored against the plain name embeddings.</summary>
    internal override bool ScoresPixelEmbeddings => !_useNativeMode;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? Forward(input) : ClassifyPixels(PredictOnnx(input));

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

    /// <inheritdoc/>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
    {
        var (preparedInput, preparedTarget) = base.PrepareTrainingPair(input, target, draw);
        if (preparedTarget is not null && preparedTarget.Rank == 2 && preparedInput.Rank == 4 && preparedInput.Shape[0] == 1)
            preparedTarget = Engine.Reshape(preparedTarget, new[] { 1, preparedTarget.Shape[0], preparedTarget.Shape[1] });
        return (preparedInput, preparedTarget);
    }

    /// <inheritdoc />
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    /// <inheritdoc />
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc />
    /// <remarks>The objective a training step minimizes: the paper's loss, or the configured loss on Predict's output.</remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        if (!(_useNativeMode && _usesPaperLoss)) return EvaluateTrainingObjective(input, target);
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return PaperLoss(input, target)[0];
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
    /// Builds CAT-Seg's network in native mode.
    /// </summary>
    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("CAT-Seg builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        var factory = new OpenVocabLayerFactory<T>(Engine, layers, Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        _network = new CatSegNetwork<T>(factory, BuildConfiguration(_options, TextEmbeddingDimension), TextEmbeddingDimension);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.IndexOf(_network.Upsample1);
    }

    /// <summary>
    /// Collects metadata describing this model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "CATSeg" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };

    /// <summary>
    /// CAT-Seg scores each name with its own sigmoid: it trains the cost map with binary cross-entropy and
    /// reads it as <c>outputs.sigmoid()</c> at inference, so a name's score is its mean sigmoid over the pixels it wins.
    /// </summary>
    internal override bool ScoresNamesIndependently => true;
}
