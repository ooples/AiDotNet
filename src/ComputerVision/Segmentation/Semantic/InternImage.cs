using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.Semantic;

/// <summary>
/// InternImage: Exploring Large-Scale Vision Foundation Models with Deformable Convolutions.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> InternImage is a semantic segmentation model that proves CNNs can compete
/// with Vision Transformers when using modern deformable convolutions. It uses DCNv3 (Deformable
/// Convolution v3) which can adaptively adjust where it "looks" in the image based on the content,
/// allowing it to focus on relevant regions for better segmentation.
///
/// Common use cases:
/// - Large-scale scene parsing (Cityscapes, ADE20K)
/// - Object detection and segmentation pipelines
/// - Foundation model applications requiring dense predictions
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - DCNv3 operator with multi-group deformable attention
/// - 4-stage hierarchical architecture (like ConvNeXt/Swin but with DCNv3)
/// - UPerNet decoder for multi-scale feature aggregation
/// - Scales from 30M (Tiny) to 1.08B (Huge) parameters
/// - Competitive with ViT-based models on ADE20K and COCO
/// </para>
/// <para>
/// <b>Reference:</b> Wang et al., "InternImage: Exploring Large-Scale Vision Foundation Models
/// with Deformable Convolutions", CVPR 2023.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an InternImage model for large-scale semantic segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 150);
/// var model = new InternImage&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new InternImage&lt;double&gt;(architecture,
///     options: new InternImageOptions { NumClasses = 150, DropRate = 0.1, ModelSize = InternImageModelSize.Tiny });
///
/// // Or load a pre-trained ONNX model for scene parsing
/// var onnxModel = new InternImage&lt;double&gt;(architecture, "internimage.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("InternImage: Exploring Large-Scale Vision Foundation Models with Deformable Convolutions", "https://arxiv.org/abs/2211.05778", Year = 2023, Authors = "Wang et al.")]
[PaperOptimizer(OptimizerKind.AdamW, WeightDecay = 0.05,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Wang et al. 2023, hyperparameter table: AdamW with a weight decay of 0.05 "
                        + "under a cosine schedule, shared across every model size. No learning rate or "
                        + "batch size is declared because both vary by size and pre-training corpus -- "
                        + "4e-3 at a batch of 4096 for the IN-1K models, 1e-3 for the IN-22K models and "
                        + "2e-5 at a batch of 512 when fine-tuning -- and the segmentation section "
                        + "states only a batch size of 16 for 160k iterations without an optimizer of "
                        + "its own. The 1e-4 rate elsewhere in the paper belongs to the detection "
                        + "models.")]
public partial class InternImage<T> : Common.SemanticSegmentationBase<T>
{
    private readonly InternImageOptions _options;

    #region Fields

    // Only InternImage's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from SemanticSegmentationBase -> SegmentationModelBase.
    private readonly InternImageModelSize _modelSize;
    private readonly int[] _channelDims;
    private readonly int _decoderDim;
    private readonly int[] _depths;
    private readonly double _dropRate;

    // The UPerNet decode head (Xiao et al. 2018) the paper segments with, fed the four stage outputs. Null when the
    // caller supplies its own layers or in ONNX mode.
    private UPerNetHead<T>? _head;

    // The index of the last encoder layer of each of the four stages (its closing LayerNorm).
    private int[] _stageEnds = [];

    // Draws the decode head's channel-dropout masks while training.
    private Random _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);

    // mmsegmentation's UPerHead settings in every InternImage segmentation config.
    private static readonly int[] UPerNetPoolScales = [1, 2, 3, 6];
    private const double UPerNetDropout = 0.1;

    #endregion

    #region Properties

    // SupportsTraining and NumClasses are inherited from SegmentationModelBase and say exactly the
    // same thing, so re-declaring them here would only create two sources of one fact.
    internal bool UseNativeMode => _useNativeMode;
    internal InternImageModelSize ModelSize => _modelSize;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance of InternImage in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration defining
    /// input dimensions (height, width, channels).</param>
    /// <param name="optimizer">The gradient-based optimizer (default: AdamW, as used in the
    /// InternImage paper for all experiments on ADE20K and COCO).</param>
    /// <param name="lossFunction">The loss function (default: CrossEntropyLoss for multi-class segmentation).</param>
    /// <param name="options">Optional model options including random seed.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable InternImage from scratch. The model uses
    /// deformable convolutions that adaptively adjust their sampling positions based on
    /// image content, giving CNN-level efficiency with transformer-level accuracy.
    /// Start with Tiny for experiments, then scale to Base or larger for production.
    /// </para>
    /// </remarks>
    public InternImage(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        InternImageOptions? options = null)
        : base(architecture, optimizer, lossFunction, Validated(options ??= new InternImageOptions()).NumClasses)
    {
        _options = options;
        Options = _options;
        _modelSize = _options.ModelSize;
        _dropRate = _options.DropRate;

        (_channelDims, _depths, _decoderDim) = GetModelConfig(_options.ModelSize);

        InitializeLayers();
    }

    /// <summary>
    /// A native model at explicit stage widths, depths and decode-head width, for tests that need the paper's
    /// topology at a size that fits a unit test. Production code uses the <see cref="InternImageModelSize"/> presets.
    /// </summary>
    /// <remarks>Built through <see cref="WithWidths"/>; private so the clone plan, which rebuilds a model through its
    /// public and internal constructors, keeps deriving the widths from the options.</remarks>
    internal static InternImage<T> WithWidths(NeuralNetworkArchitecture<T> architecture, InternImageOptions options, int[] channelDims, int[] depths, int decoderDim)
        => new(architecture, options, channelDims, depths, decoderDim);

    private InternImage(NeuralNetworkArchitecture<T> architecture, InternImageOptions options, int[] channelDims, int[] depths, int decoderDim)
        : base(architecture, null, null, Validated(options).NumClasses)
    {
        _options = options;
        Options = _options;
        _modelSize = _options.ModelSize;
        _dropRate = _options.DropRate;
        (_channelDims, _depths, _decoderDim) = (channelDims.ToArray(), depths.ToArray(), decoderDim);
        InitializeLayers();
    }

    /// <summary>
    /// Creates InternImage's paper-specified AdamW default when the caller supplies no optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These are the exact hyper-parameters the constructor used to inline
    /// (<c>optimizer ?? new AdamWOptimizer&lt;...&gt;(this, ...)</c>). They live here because a
    /// base-constructor argument cannot reference <c>this</c>; the base resolves this lazily after
    /// construction, which is what makes the default expressible at all.
    /// </para>
    /// </remarks>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
        => new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = 6e-5,
                WeightDecay = 0.05,
                EnableGradientClipping = true,
                MaxGradientNorm = 5.0,
            });

    /// <summary>
    /// Initializes a new instance of InternImage in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained InternImage from an ONNX file for fast inference.
    /// ONNX mode does not support training. Use the native constructor for fine-tuning.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if ONNX path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if ONNX file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if ONNX runtime fails to load the model.</exception>
    public InternImage(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        InternImageOptions? options = null)
        : base(architecture, onnxModelPath, Validated(options ??= new InternImageOptions()).NumClasses)
    {
        _options = options;
        Options = _options;
        _modelSize = _options.ModelSize;
        _dropRate = _options.DropRate;

        (_channelDims, _depths, _decoderDim) = GetModelConfig(_options.ModelSize);

        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options (such as an IgnoreIndex this model
    // cannot honour) fail before the layers are built or the ONNX session opens.
    private static InternImageOptions Validated(InternImageOptions options)
    {
        options.Validate();
        return options;
    }

    #endregion

    #region Public Methods

    /// <summary>
    /// Runs a forward pass through InternImage to produce per-pixel segmentation logits.
    /// </summary>
    /// <param name="input">Input image tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>Per-pixel class logits tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pass in an image and get back a map where each pixel has scores for
    /// every class. The DCNv3 encoder adaptively focuses on relevant regions, while the UPerNet
    /// decoder aggregates multi-scale features for accurate predictions.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return !_useNativeMode ? PredictOnnx(input) : Forward(input);
    }

    #endregion

    #region Private Methods

    private static (int[] ChannelDims, int[] Depths, int DecoderDim) GetModelConfig(
        InternImageModelSize modelSize)
    {
        return modelSize switch
        {
            InternImageModelSize.Tiny => ([64, 128, 256, 512], [4, 4, 18, 4], 512),
            InternImageModelSize.Small => ([80, 160, 320, 640], [4, 4, 21, 4], 512),
            InternImageModelSize.Base => ([112, 224, 448, 896], [4, 4, 21, 4], 512),
            // OpenGVLab/InternImage segmentation/configs/ade20k/upernet_internimage_{xl,h}: every UperNet head is
            // mmseg's default 512 channels; XL's stage depths are [5, 5, 24, 5].
            InternImageModelSize.XL => ([192, 384, 768, 1536], [5, 5, 24, 5], 512),
            InternImageModelSize.Huge => ([320, 640, 1280, 2560], [6, 6, 32, 6], 512),
            _ => ([64, 128, 256, 512], [4, 4, 18, 4], 512)
        };
    }

    /// <summary>
    /// The exclusive end index of each stage in the encoder layer list. Every channel LayerNorm is three layers (to
    /// channels-last, LayerNorm, back). The stem is a convolution, LayerNorm, GELU, convolution and LayerNorm (9 layers);
    /// a later stage opens with a stride-2 convolution and its LayerNorm (4 layers); every stage then runs its blocks and
    /// closes with a LayerNorm (3 layers).
    /// </summary>
    internal static int[] StageEnds(int[] depths)
    {
        var ends = new int[4];
        int end = 0;
        for (int stage = 0; stage < 4; stage++)
        {
            end += (stage == 0 ? 9 : 4) + depths[stage] + 3;
            ends[stage] = end;
        }
        return ends;
    }

    /// <summary>The stage widths and decode-head width of a size.</summary>
    internal static (int[] ChannelDims, int DecoderDim) HeadConfig(InternImageModelSize size)
    {
        var (dims, _, decoder) = GetModelConfig(size);
        return (dims, decoder);
    }

    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        if (_head is null) return base.Forward(input);
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        // The four encoder stage outputs (1/4 ... 1/32) feed the UperNet decode head.
        var stages = StagedEncoder.Run(Layers, _stageEnds, input);
        var logits = _head.Forward(stages, IsTrainingMode, _trainingRandom);
        return hasBatch ? logits : RemoveBatchDimension(logits);
    }

    /// <inheritdoc />
    /// <remarks>The decode head reads every encoder stage, so the training forward runs the same graph as prediction.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    /// <remarks>The encoder's lazy layers are resolved from the input shape at construction.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
        if (_head is null) base.ResolveLazyLayerShapes();
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => _head is null ? base.GetNamedLayerActivations(input) : ObservedLayerActivations(input);

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);

        var inputData = new float[input.Length];
        NumOps.ToFloatSpan(input.Data.Span.Slice(0, input.Length), inputData);
        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "pixel_values";
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, onnxInput)
        };

        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputShape = outputTensor.Dimensions.ToArray();
        var outputData = new T[outputTensor.Length];
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span, outputData);
        var result = new Tensor<T>(outputShape, new Vector<T>(outputData));
        if (!hasBatch) result = RemoveBatchDimension(result);
        return result;
    }

    #endregion

    #region Abstract Implementation

    /// <summary>
    /// Initializes the DCNv3 encoder and UPerNet decoder layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In native mode, creates the 4-stage DCNv3 encoder that uses deformable
    /// convolutions to adaptively sample relevant image regions, followed by a UPerNet decoder that
    /// aggregates multi-scale features for segmentation. In ONNX mode, no layers are created.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) { ClearLayers(); return; }

        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            _encoderLayerEnd = Architecture.Layers.Count / 2;
        }
        else
        {
            var encoderLayers = LayerHelper<T>.CreateInternImageEncoderLayers(
                _channels, _height, _width, _channelDims, _depths, _dropRate).ToList();
            _encoderLayerEnd = encoderLayers.Count;
            Layers.AddRange(encoderLayers);
            StagedEncoder.ResolveShapes(Layers, _encoderLayerEnd, new[] { _channels, _height, _width });
            _stageEnds = StageEnds(_depths);
            var found = FindStageEnds(encoderLayers);
            for (int s = 0; s < 4; s++)
                if (found[s] + 1 != _stageEnds[s])
                    throw new InvalidOperationException("The InternImage encoder layout does not match its stage table.");

            var headLayers = new List<LayerBase<T>>();
            _head = new UPerNetHead<T>(Engine, headLayers, _channelDims, _decoderDim, _numClasses,
                UPerNetPoolScales, _dropRate);
            int seed = _options.Seed ?? 42;
            _head.Initialize(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
            _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1);
            Layers.AddRange(headLayers);
        }
    }

    // A stage is a run of InternImage blocks closed by its LayerNorm, which LayerHelper emits as three layers
    // (to channels-last, LayerNorm, back to channels-first); the stage output is the last of those three.
    private static int[] FindStageEnds(IReadOnlyList<ILayer<T>> encoderLayers)
    {
        var ends = new List<int>();
        for (int i = 0; i < encoderLayers.Count; i++)
        {
            bool blockRunEnds = encoderLayers[i] is InternImageBlockLayer<T>
                && (i + 1 == encoderLayers.Count || encoderLayers[i + 1] is not InternImageBlockLayer<T>);
            if (blockRunEnds) ends.Add(i + 3);
        }

        if (ends.Count != 4 || ends[^1] != encoderLayers.Count - 1)
            throw new InvalidOperationException("The InternImage encoder must close each of its four stages with a LayerNorm.");
        return ends.ToArray();
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Collects metadata describing this InternImage model.
    /// </summary>
    /// <returns>Model metadata with type, configuration, and serialized data.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns a summary of the model including its type, dimensions,
    /// class count, and serialized weights for saving or display.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "InternImage" },
                { "Description", "InternImage Semantic Segmentation (DCNv3)" },
                { "InputHeight", _height }, { "InputWidth", _width }, { "InputChannels", _channels },
                { "NumClasses", _numClasses }, { "ModelSize", _modelSize.ToString() },
                { "DecoderDim", _decoderDim }, { "DropRate", _dropRate },
                { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    #endregion
}
