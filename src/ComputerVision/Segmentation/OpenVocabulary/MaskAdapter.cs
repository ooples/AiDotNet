using AiDotNet.LearningRateSchedulers;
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
/// Mask-Adapter: Adding SAM to open-vocabulary segmentation via mask prediction.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Enhanced open-vocabulary segmentation. SAM-guided mask proposals for open-vocab models.
///
/// Common use cases:
/// - Enhanced open-vocabulary segmentation
/// - SAM-guided mask proposals for open-vocab models
/// - Improved boundary quality in zero-shot segmentation
/// - Plug-and-play mask refinement
/// </para>
/// <para>
/// <b>Architecture</b> (hustvl/MaskAdapter, ground-truth warm-up <c>mask_adapter_convnext_large_cocopan</c>): the image
/// is resized to 768 x 768 for a frozen open_clip ConvNeXt-L; its last stage pooled and projected by CLIP's head gives
/// each mask's embedding. The mask-adapter downscales each mask (two stride-2 convolutions with LayerNorm and GELU),
/// adds it to CLIP's dense embeddings, and runs a 1 x 1 fuse convolution, three ConvNeXt blocks, a LayerNorm and a
/// 1 x 1 convolution to 16 semantic activation maps; the pixel-softmax of their log-sigmoid pools CLIP's last stage, the
/// 16 pooled vectors pass CLIP's head and are averaged, and the mask is classified by cosine against the class text
/// embeddings (averaged over ViLD's 14 templates) and a learned void embedding, times CLIP's logit scale (at most 100).
/// Predict returns <c>sum_m softmax(class_m) * mask_m</c> per class at the input's size.
/// </para>
/// <para>
/// <b>Masks.</b> Mask-Adapter classifies masks a mask generator proposes (FC-CLIP's, or the ground truth in the
/// warm-up evaluation). This model has no mask generator: Predict proposes one mask per class from CLIP's own
/// zero-shot dense prediction (each pixel's most similar class on CLIP's dense embeddings), and training uses the
/// ground-truth mask of every class present, as the ground-truth warm-up does.
/// </para>
/// <para>
/// <b>Training</b> follows the paper: without a loss function, cross-entropy (weight 2) of the ground-truth masks'
/// class logits, with CLIP frozen. Differences from the reference: no FC-CLIP mask proposals (above), at most every
/// class's mask rather than 32 sampled ones, pixel normalization is left to the caller, and the text tower is the
/// supplied <see cref="ITextEncoder{T}"/>.
/// </para>
/// <para>
/// <b>ONNX mode:</b> the graph must output pixel embeddings <c>[B, D, H, W]</c>, which are scored against the class
/// text embeddings (cosine over the temperature).
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a MaskAdapter model for SAM-enhanced open-vocabulary segmentation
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
/// var model = new MaskAdapter&lt;double&gt;(architecture, textEncoder);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new MaskAdapter&lt;double&gt;(architecture, textEncoder,
///     options: new MaskAdapterOptions { NumClasses = 150, NumOutputMaps = 16 });
///
/// // Or load a pre-trained ONNX model for improved boundary quality
/// var onnxModel = new MaskAdapter&lt;double&gt;(architecture, "maskadapter.onnx", textEncoder, options: null);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Mask-Adapter: The Devil is in the Masks for Open-Vocabulary Segmentation", "https://arxiv.org/abs/2412.04533", Year = 2025, Authors = "Yongkang Li, Tianheng Cheng, Wenyu Liu, Xinggang Wang")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, WeightDecay = 0.05,
                ReferenceBatchSize = 8, Schedule = LearningRateSchedulerType.MultiStep,
                Source = "Li et al. 2024, Sec. 4.1: AdamW with an initial learning rate of 1e-4, a "
                        + "weight decay of 0.05 and a multi-step learning rate decay schedule, training "
                        + "the first phase on COCO-Panoptic or COCO-Stuff for 20 epochs at a batch size "
                        + "of 8. The decay milestones are not stated, so none are declared.")]
public partial class MaskAdapter<T> : Common.OpenVocabSegmentationBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly MaskAdapterOptions _options;
    // The paper's objective is selected by its marker loss, which a clone carries over with the loss function.
    private bool _usesPaperLoss => LossFunction is OpenVocabularyPaperLoss<T>;
    private MaskAdapterNetwork<T>? _network;
    private PromptEnsemble<T>? _prompts;

    internal bool UseNativeMode => _useNativeMode;

    /// <summary>The native network.</summary>
    internal MaskAdapterNetwork<T> Network => _network ?? throw new InvalidOperationException("Mask-Adapter has no native network in ONNX mode.");

    /// <summary>Loads the native network from a PyTorch state dict of the official implementation (the checkpoint's own
    /// tensor names; see the network's <c>LoadTorchWeights</c>).</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    /// <summary>
    /// Initializes Mask-Adapter in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions (640 x 640 when unset).</param>
    /// <param name="textEncoder">CLIP text encoder; the CLIP image projection maps to its TextEmbeddingDimension.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: the paper's AdamW).</param>
    /// <param name="lossFunction">Loss function on Predict's output, or null for the paper's training loss.</param>
    /// <param name="options">Optional model options.</param>
    public MaskAdapter(NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        MaskAdapterOptions? options = null)
        : base(architecture, optimizer, lossFunction ?? PaperLossFor(options ??= new MaskAdapterOptions()), textEncoder, Validated(options ??= new MaskAdapterOptions()))
    {
        _options = options; Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 640;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 640;
        InitializeLayers();
        SetBaseTrainOptimizer(Optimizer);
    }

    /// <summary>
    /// Initializes Mask-Adapter in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="textEncoder">CLIP text encoder whose embeddings the ONNX pixel embeddings are scored against.</param>
    /// <param name="options">Model options, or <c>null</c> for the defaults.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public MaskAdapter(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ITextEncoder<T> textEncoder,
        MaskAdapterOptions? options)
        : base(architecture, onnxModelPath, textEncoder, Validated(options ??= new MaskAdapterOptions()), maxCategories: 256, maxPromptLength: 77)
    {
        _options = options; Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 640;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 640;
        InitializeLayers();
    }

    private static ILossFunction<T> PaperLossFor(MaskAdapterOptions options)
        => new OpenVocabularyPaperLoss<T>(options.NumClasses, options.IgnoreIndex, outputsScores: true);

    private static MaskAdapterOptions Validated(MaskAdapterOptions options)
    {
        options.Validate();
        return options;
    }

    /// <summary>Mask-Adapter's AdamW (lr 1e-4, weight decay 0.05, full-model gradient clipping 1.0).</summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
        => new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = 1e-4,
                WeightDecay = 0.05,
                UseAdaptiveLearningRate = false,
                UseAdaptiveBetas = false,
                UseAMSGrad = false,
                EnableGradientClipping = true,
                MaxGradientNorm = 1.0,
            });

    /// <summary>The network configuration <paramref name="options"/> select for text embeddings of width
    /// <paramref name="textDim"/>.</summary>
    internal static MaskAdapterConfiguration BuildConfiguration(MaskAdapterOptions options, int textDim)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        return new MaskAdapterConfiguration
        {
            Clip = new ClipConvNeXtConfiguration
            {
                Dims = (int[])options.ClipDims.Clone(),
                Depths = (int[])options.ClipDepths.Clone(),
                OutputDim = textDim,
                MlpHead = options.ClipMlpHead,
            },
            ClipResolution = options.ClipResolution,
            MaskInChannels = options.MaskInChannels,
            Channels = options.AdapterChannels,
            OutputMaps = options.NumOutputMaps,
            Blocks = options.AdapterBlocks,
        };
    }

    /// <summary>The parameters of the network <paramref name="options"/> build (frozen ConvNeXt CLIP tower, adapter, void
    /// embedding); 214,679,920 for the paper's configuration with 768-wide text embeddings.</summary>
    internal static long AnalyticParameterCount(MaskAdapterOptions options, int textDim)
    {
        var c = BuildConfiguration(options, textDim);
        return ClipConvNeXt<T>.ParameterCount(c.Clip) + MaskAdapterNetwork<T>.AdapterParameterCount(c) + textDim;
    }

    /// <inheritdoc/>
    internal override bool OutputsProbabilities => _useNativeMode;

    private T LogitScale => NumOps.FromDouble(Math.Min(NumOps.ToDouble(_logitScale), 100.0));

    /// <inheritdoc/>
    /// <remarks>Per-class probabilities <c>[B, K, H, W]</c> at the input's size: <c>sum_m softmax(class_m)[k] *
    /// mask_m</c> over one zero-shot CLIP mask per class (see the class remarks).</remarks>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        int b = input.Shape[0], height = input.Shape[2], width = input.Shape[3];
        var text = ClassText();
        var (features, dense) = Network.Encode(input);
        var masks = ZeroShotMasks(dense, text);                                                             // [B, K, h, w]
        var classLogits = Network.Classify(features, dense, masks, text, LogitScale);                       // [B, K, K + 1]
        int n = masks.Shape[1], k = classLogits.Shape[2] - 1;
        var probabilities = Engine.TensorNarrow(Engine.Softmax(classLogits, 2), 2, 0, k);                   // [B, N, K]
        var upsampled = Engine.Reshape(OpenVocabOps.Resize(masks, height, width), new[] { b, n, height * width });
        var semantic = Engine.BatchMatMul(Engine.TensorPermute(probabilities, new[] { 0, 2, 1 }), upsampled);
        var output = Engine.Reshape(semantic, new[] { b, k, height, width });
        return hasBatch ? output : RemoveBatchDimension(output);
    }

    private Tensor<T> ClassText()
    {
        _prompts ??= new PromptEnsemble<T>(_textEncoder, PromptEnsemble<T>.VildTemplates);
        return _prompts.Averaged(ActiveClassNames);
    }

    // One binary mask per class: the pixels whose dense CLIP embedding is most similar to that class's text.
    private Tensor<T> ZeroShotMasks(Tensor<T> dense, Tensor<T> text)
    {
        int b = dense.Shape[0], e = dense.Shape[1], h = dense.Shape[2], w = dense.Shape[3], k = text.Shape[0];
        var pixels = Engine.Reshape(OpenVocabOps.Normalize(dense, 1), new[] { b, e, h * w });
        var rows = Engine.TensorBroadcastTo(Engine.Reshape(text, new[] { 1, k, e }), new[] { b, k, e });
        var similarity = Engine.TensorMatMul(rows, pixels);                                                 // [B, K, hw]
        var winners = Engine.TensorArgMax(similarity, 1);                                                   // [B, hw]
        var oneHot = Engine.Reshape(Engine.TensorOneHot<T>(Engine.Reshape(winners, new[] { b * h * w }), k), new[] { b, h * w, k });
        var masks = Engine.TensorPermute(oneHot, new[] { 0, 2, 1 });                                        // [B, K, hw]
        return Engine.StopGradient(Engine.Reshape(masks, new[] { b, k, h, w }));
    }

    /// <summary>
    /// Trains with Mask-Adapter's mask classification loss when no loss function was given to the constructor.
    /// </summary>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
    {
        if (!_usesPaperLoss) return false;
        if (!_useNativeMode) throw new NotSupportedException("Training is not supported in ONNX inference mode.");
        TrainWithCustomObjective(input, expected, PaperLoss);
        return true;
    }

    /// <summary>
    /// Mask-Adapter's loss of one batch: each class's ground-truth mask is classified, and the cross-entropy of the
    /// present classes' logits (absent classes are ignored, as the reference pads with label -1) is weighted by 2.
    /// </summary>
    internal Tensor<T> PaperLoss(Tensor<T> input, Tensor<T> expected)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (expected is null) throw new ArgumentNullException(nameof(expected));
        var batched = input.Rank == 4 ? input : AddBatchDimension(input);
        int b = batched.Shape[0], k = _numClasses;
        var labels = OpenVocabOps.ClassIndexMap(expected, b, k);
        var masks = OpenVocabOps.OneHot(labels, k, _options.IgnoreIndex);                                    // [B, K, H, W]
        // Mask m of image i is labelled with class m when that class is present; absent classes get an all-zero row.
        var target = new T[b * k * (k + 1)];
        var span = masks.Cast<double>().ToArray();
        int hw = masks.Shape[2] * masks.Shape[3], valid = 0;
        for (int i = 0; i < b; i++)
            for (int m = 0; m < k; m++)
                for (int p = 0; p < hw; p++)
                    if (span[(i * k + m) * hw + p] > 0)
                    {
                        target[(i * k + m) * (k + 1) + m] = NumOps.One;
                        valid++;
                        break;
                    }
        var (features, dense) = Network.Encode(batched);
        var logits = Network.Classify(features, dense, masks, ClassText(), LogitScale);                    // [B, K, K + 1]
        var oneHot = new Tensor<T>(new[] { b, k, k + 1 }, new Vector<T>(target));
        var nll = Engine.TensorNegate(Engine.ReduceSum(Engine.TensorMultiply(oneHot, Engine.TensorLogSoftmax(logits, 2)), new[] { 0, 1, 2 }, false));
        return Engine.TensorMultiplyScalar(nll, NumOps.FromDouble(valid == 0 ? 0.0 : 2.0 / valid));
    }

    /// <inheritdoc/>
    /// <remarks>Mask-Adapter keeps the CLIP tower frozen (in evaluation mode, as FC-CLIP's backbone).</remarks>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
    {
        if (_network is null) return parameters;
        var network = _network;
        var frozen = new HashSet<Tensor<T>>(
            Training.TapeTrainingStep<T>.CollectParameters((network.Clip.AllLayers()).Cast<ILayer<T>>().ToList(), -1),
            Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        return parameters.Where(p => !frozen.Contains(p)).ToList();
    }

    /// <inheritdoc/>
    /// <remarks>The CLIP tower's layers are declared frozen.</remarks>
    protected override AiDotNet.Models.Parameters.ParameterSlotRole ResolveLayerParameterRole(int layerIndex, AiDotNet.Models.Parameters.ParameterSlotRole declared)
    {
        if (declared != AiDotNet.Models.Parameters.ParameterSlotRole.Trainable || _network is null) return declared;
        var layer = Layers[layerIndex];
        return _network.Clip.AllLayers().Any(l => ReferenceEquals(l, layer))
            ? AiDotNet.Models.Parameters.ParameterSlotRole.Frozen
            : declared;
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

    /// <summary>
    /// Mask-Adapter derives the ground-truth masks and their labels from the target on the host, which a compiled training plan would replay as constants, so this model trains on the eager tape.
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
    /// Builds Mask-Adapter's network in native mode.
    /// </summary>
    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("Mask-Adapter builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        var factory = new OpenVocabLayerFactory<T>(Engine, layers, Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        _network = new MaskAdapterNetwork<T>(factory, BuildConfiguration(_options, TextEmbeddingDimension), TextEmbeddingDimension);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.IndexOf(_network.Downscale1);
    }

    /// <summary>
    /// Collects metadata describing this model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "MaskAdapter" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };
}
