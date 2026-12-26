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
/// ViT-Adapter: Vision Transformer Adapter for Dense Predictions.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> ViT-Adapter enables plain Vision Transformers (ViTs) to handle dense
/// prediction tasks like semantic segmentation without changing the ViT architecture. It adds
/// lightweight "adapter" modules that inject multi-scale spatial information into the ViT,
/// letting it produce features at different resolutions needed for pixel-level predictions.
///
/// Common use cases:
/// - Semantic segmentation using pre-trained ViT backbones (DINOv2, MAE, BEiT)
/// - Object detection with ViT encoders
/// - Any dense prediction task where you want to leverage powerful ViT pretraining
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Spatial Prior Module: injects multi-scale spatial priors into plain ViT
/// - Spatial Interaction Module: enables feature interaction between adapter and ViT
/// - Works with any plain ViT (ViT-S, ViT-B, ViT-L) without modifying the backbone
/// - Adds only ~3% extra parameters on top of the base ViT
/// - SOTA on ADE20K with BEiT-L backbone (58.0 mIoU)
/// </para>
/// <para>
/// <b>Reference:</b> Chen et al., "Vision Transformer Adapter for Dense Predictions",
/// ICLR 2023 Spotlight.
/// </para>
/// <para>
/// <b>Implementation status:</b> this class does not build the architecture described above. This note describes its
/// default native layers; layers supplied through <c>Architecture.Layers</c>, or an ONNX model, run in their place
/// and are whatever the caller provides. The default layers are the library's shared convolutional segmentation
/// baseline: strided convolution stages with normalization and
/// ReLU, followed by a small convolutional head that predicts per-pixel class logits. Several segmentation
/// classes use this same network, so it trains and predicts as a dense segmentation CNN but has none of this
/// paper's specific components (such as transformer attention, mask queries, state-space blocks or prompt
/// encoders), its receptive field is bounded by its convolutions, and the paper's published checkpoints do not
/// load into it.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a ViT-Adapter model for dense prediction with a plain ViT backbone
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 150);
/// var model = new ViTAdapter&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new ViTAdapter&lt;double&gt;(architecture,
///     options: new ViTAdapterOptions { NumClasses = 150, DropRate = 0.1, ModelSize = ViTAdapterModelSize.Base });
///
/// // Or load a pre-trained ONNX model for inference
/// var onnxModel = new ViTAdapter&lt;double&gt;(architecture, "vitadapter.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Vision Transformer Adapter for Dense Predictions", "https://arxiv.org/abs/2205.08534", Year = 2023, Authors = "Chen et al.")]
public partial class ViTAdapter<T> : Common.SemanticSegmentationBase<T>
{
    private readonly ViTAdapterOptions _options;

    /// <summary>No clipping: czczup/ViT-Adapter fd64a51, whose ADE20K UperNet configurations use MMSegmentation's
    /// schedule_160k with an empty optimizer_config.</summary>
    private protected override double PaperGradientClipNorm => 0.0;

    /// <inheritdoc />
    protected override double DefaultLearningRate => _options.LearningRate;
    /// <inheritdoc />
    protected override double DefaultWeightDecay => _options.WeightDecay;

    #region Fields

    // Only ViT-Adapter's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from SemanticSegmentationBase -> SegmentationModelBase.
    private readonly ViTAdapterModelSize _modelSize;
    private readonly int _embedDim;
    private readonly int _decoderDim;
    private readonly int[] _depths;
    private readonly int[] _numHeads;
    private readonly double _dropRate;

    private UPerNetHead<T>? _head;
    private int[] _stageEnds = Array.Empty<int>();
    private Random _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);

    #endregion

    #region Properties

    // SupportsTraining and NumClasses are inherited from SegmentationModelBase and say exactly the
    // same thing, so re-declaring them here would only create two sources of one fact.
    internal bool UseNativeMode => _useNativeMode;
    internal ViTAdapterModelSize ModelSize => _modelSize;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance of ViT-Adapter in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture configuration defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW, as used in all ViT-Adapter
    /// experiments with layer-wise learning rate decay).</param>
    /// <param name="lossFunction">Loss function (default: CrossEntropyLoss).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable ViT-Adapter. The adapter modules add spatial
    /// information to a plain ViT so it can produce multi-scale features needed for segmentation.
    /// If you have a pre-trained ViT backbone (from DINOv2, MAE, etc.), ViT-Adapter lets you
    /// adapt it for segmentation with minimal extra parameters.
    /// </para>
    /// </remarks>
    public ViTAdapter(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        ViTAdapterOptions? options = null)
        : base(architecture, optimizer, lossFunction, Validated(options ??= new ViTAdapterOptions()).NumClasses)
    {
        _options = options;
        Options = _options;
        _modelSize = _options.ModelSize;
        _dropRate = _options.DropRate;

        (_embedDim, _depths, _numHeads, _decoderDim) = GetModelConfig(_options.ModelSize);

        InitializeLayers();
    }

    /// <summary>
    /// A native model at an explicit embedding width, stage depths and decode-head width, for tests that need the
    /// paper's topology at a size that fits a unit test. Production code uses the <see cref="ViTAdapterModelSize"/> presets.
    /// </summary>
    /// <remarks>Built through <see cref="WithWidths"/>; private so the clone plan, which rebuilds a model through its
    /// public and internal constructors, keeps deriving the widths from the options.</remarks>
    internal static ViTAdapter<T> WithWidths(NeuralNetworkArchitecture<T> architecture, ViTAdapterOptions options, int embedDim, int[] depths, int decoderDim)
        => new(architecture, options, embedDim, depths, decoderDim);

    private ViTAdapter(NeuralNetworkArchitecture<T> architecture, ViTAdapterOptions options, int embedDim, int[] depths, int decoderDim)
        : base(architecture, null, null, Validated(options).NumClasses)
    {
        _options = options;
        Options = _options;
        _modelSize = _options.ModelSize;
        _dropRate = _options.DropRate;
        (_embedDim, _depths, _numHeads, _decoderDim) = (embedDim, depths.ToArray(), new[] { 1, 1, 1, 1 }, decoderDim);
        InitializeLayers();
    }

    /// <summary>
    /// Initializes a new instance of ViT-Adapter in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained ViT-Adapter from an ONNX file for fast inference.
    /// ONNX mode does not support training.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if ONNX path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if ONNX file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if ONNX runtime fails.</exception>
    public ViTAdapter(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ViTAdapterOptions? options = null)
        : base(architecture, onnxModelPath, Validated(options ??= new ViTAdapterOptions()).NumClasses)
    {
        _options = options;
        Options = _options;
        _modelSize = _options.ModelSize;
        _dropRate = _options.DropRate;

        (_embedDim, _depths, _numHeads, _decoderDim) = GetModelConfig(_options.ModelSize);

        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options (such as an IgnoreIndex this model
    // cannot honour) fail before the layers are built or the ONNX session opens.
    private static ViTAdapterOptions Validated(ViTAdapterOptions options)
    {
        options.Validate();
        return options;
    }

    #endregion

    #region Public Methods

    /// <summary>
    /// Runs a forward pass through the adapted ViT to produce per-pixel segmentation logits.
    /// </summary>
    /// <param name="input">Input image tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>Per-pixel class logits tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The image passes through the ViT backbone enhanced with adapter modules
    /// that provide multi-scale spatial features, then through the decoder for per-pixel predictions.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return !_useNativeMode ? PredictOnnx(input) : Forward(input);
    }

    #endregion

    #region Private Methods

    private static (int EmbedDim, int[] Depths, int[] NumHeads, int DecoderDim) GetModelConfig(
        ViTAdapterModelSize modelSize)
    {
        return modelSize switch
        {
            // czczup/ViT-Adapter segmentation/configs/ade20k/upernet_*_adapter_*: every UperNet head is mmseg's
            // default 512 channels.
            ViTAdapterModelSize.Small => (384, [2, 2, 2, 2], [6, 6, 6, 6], 512),
            ViTAdapterModelSize.Base => (768, [2, 2, 2, 2], [12, 12, 12, 12], 512),
            ViTAdapterModelSize.Large => (1024, [2, 2, 2, 2], [16, 16, 16, 16], 512),
            _ => (768, [2, 2, 2, 2], [12, 12, 12, 12], 512)
        };
    }

    /// <summary>The exclusive end index of each stage: a patch-embedding convolution, then three layers per block.</summary>
    internal static int[] StageEnds(int[] depths)
    {
        var ends = new int[4];
        int end = 0;
        for (int stage = 0; stage < 4; stage++)
        {
            end += 1 + 3 * depths[stage];
            ends[stage] = end;
        }
        return ends;
    }

    /// <summary>The encoder's four pyramid widths, [D/4, D/2, D, D] (the reference pyramid is D wide at every level).</summary>
    internal static int[] StageChannels(int embedDim) => new[] { embedDim / 4, embedDim / 2, embedDim, embedDim };

    /// <summary>The embedding width and decode-head width of a size.</summary>
    internal static (int EmbedDim, int DecoderDim) HeadConfig(ViTAdapterModelSize size)
    {
        var (dim, _, _, decoder) = GetModelConfig(size);
        return (dim, decoder);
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
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var inputData = new float[input.Length];
        NumOps.ToFloatSpan(input.Data.Span.Slice(0, input.Length), inputData);
        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "pixel_values";
        using var results = _onnxSession.Run(new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) });
        var outputTensor = results.First().AsTensor<float>();
        var outputData = new T[outputTensor.Length];
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span, outputData);
        var result = new Tensor<T>(outputTensor.Dimensions.ToArray(), new Vector<T>(outputData));
        if (!hasBatch) result = RemoveBatchDimension(result);
        return result;
    }

    #endregion

    #region Abstract Implementation

    /// <summary>
    /// Initializes the ViT + adapter encoder and decoder layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In native mode, creates the ViT backbone with spatial prior adapter
    /// modules and a decoder head. The adapter modules add multi-scale spatial information that
    /// plain ViTs lack. In ONNX mode, no layers are created.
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
            var encoderLayers = LayerHelper<T>.CreateViTAdapterEncoderLayers(
                _channels, _height, _width, _embedDim, _depths, _numHeads, _dropRate).ToList();
            _encoderLayerEnd = encoderLayers.Count;
            Layers.AddRange(encoderLayers);
            StagedEncoder.ResolveShapes(Layers, _encoderLayerEnd, new[] { _channels, _height, _width });
            _stageEnds = StageEnds(_depths);

            // UperNet decode head of the reference mmseg configs: PPM (pool scales 1, 2, 3, 6) on the last stage,
            // FPN laterals on the others, 3x3 fusion, dropout (DropRate, the reference 0.1) and a 1x1 classifier, all at 512 channels.
            var headLayers = new List<LayerBase<T>>();
            _head = new UPerNetHead<T>(Engine, headLayers, StageChannels(_embedDim), _decoderDim, _numClasses, new[] { 1, 2, 3, 6 }, _dropRate);
            int seed = _options.Seed ?? 42;
            _head.Initialize(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
            _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1);
            Layers.AddRange(headLayers);
        }
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Collects model metadata.
    /// </summary>
    /// <returns>Model metadata with configuration and serialized data.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Summary of the model for saving, comparing, or display.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "ViTAdapter" }, { "Description", "ViT-Adapter Semantic Segmentation" },
                { "InputHeight", _height }, { "InputWidth", _width }, { "InputChannels", _channels },
                { "NumClasses", _numClasses }, { "ModelSize", _modelSize.ToString() },
                { "EmbedDim", _embedDim }, { "DecoderDim", _decoderDim }, { "DropRate", _dropRate },
                { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    #endregion
}
