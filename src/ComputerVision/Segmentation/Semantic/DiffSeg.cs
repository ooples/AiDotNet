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
/// DiffSeg: Unsupervised Semantic Segmentation from Diffusion Model Self-Attention Maps.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> DiffSeg produces segmentation maps without any training labels by
/// leveraging the self-attention maps inside a diffusion model. The idea is that diffusion
/// models learn to "attend" to semantically similar regions when generating images, and
/// DiffSeg repurposes those attention patterns to group pixels into coherent segments.
///
/// Common use cases:
/// - Unsupervised image segmentation (no labels needed at all)
/// - Automatic annotation/pre-labeling for new datasets
/// - Understanding what a diffusion model has learned about image structure
/// - Research into emergent visual representations in generative models
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Extracts self-attention maps from a pre-trained Stable Diffusion UNet
/// - Merges attention heads and layers into a single affinity matrix
/// - Applies iterative attention map merging to produce coherent segments
/// - Completely training-free: uses frozen diffusion model weights only
/// </para>
/// <para>
/// <b>Reference:</b> Tian et al., "Diffuse, Attend, and Segment: Unsupervised Zero-Shot
/// Segmentation using Stable Diffusion", arXiv 2023.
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
/// load into it. DiffSeg itself is training-free (it clusters Stable Diffusion self-attention maps); this class
/// is a trainable CNN instead.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a DiffSeg model for unsupervised segmentation from diffusion attention
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 150);
/// var model = new DiffSeg&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new DiffSeg&lt;double&gt;(architecture,
///     options: new DiffSegOptions { NumClasses = 150, DropRate = 0.1 });
///
/// // Or load a pre-trained ONNX model for label-free segmentation
/// var onnxModel = new DiffSeg&lt;double&gt;(architecture, "diffseg.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
// Citation URL corrected: the arXiv id for this title is 2308.12469, not 2305.02015.
[ResearchPaper("Diffuse, Attend, and Segment: Unsupervised Zero-Shot Segmentation using Stable Diffusion", "https://arxiv.org/abs/2308.12469", Year = 2023, Authors = "Junjiao Tian, Lavisha Aggarwal, Andrea Colber, Zunzhi You, Eldhose Iype, Haiyang Sheng")]
public partial class DiffSeg<T> : Common.SemanticSegmentationBase<T>
{
    private readonly DiffSegOptions _options;

    #region Fields

    // Only DiffSeg's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from SemanticSegmentationBase -> SegmentationModelBase.
    private readonly int[] _channelDims;
    private int[] _stageEnds = Array.Empty<int>();
    private bool _paperDecoder;
    private readonly int[] _depths;
    private readonly double _dropRate;

    #endregion

    #region Properties

    // SupportsTraining and NumClasses are inherited from SegmentationModelBase and say exactly the
    // same thing, so re-declaring them here would only create two sources of one fact.
    internal bool UseNativeMode => _useNativeMode;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes DiffSeg in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function (default: CrossEntropyLoss).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a DiffSeg model that extracts self-attention maps from
    /// diffusion model layers and merges them into coherent segments. While designed for
    /// unsupervised use, this mode allows optional supervised fine-tuning.
    /// </para>
    /// </remarks>
    public DiffSeg(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        DiffSegOptions? options = null)
        : base(architecture, optimizer, lossFunction, Validated(options ??= new DiffSegOptions()).NumClasses)
    {
        _options = options;
        Options = _options;
        _dropRate = _options.DropRate;

        _channelDims = [64, 128, 256, 512];
        _depths = [2, 2, 2, 2];

        InitializeLayers();
    }

    /// <summary>
    /// Initializes DiffSeg in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained DiffSeg for unsupervised inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if file not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if ONNX load fails.</exception>
    public DiffSeg(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        DiffSegOptions? options = null)
        : base(architecture, onnxModelPath, Validated(options ??= new DiffSegOptions()).NumClasses)
    {
        _options = options;
        Options = _options;
        _dropRate = _options.DropRate;

        _channelDims = [64, 128, 256, 512];
        _depths = [2, 2, 2, 2];

        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options (such as an IgnoreIndex this model
    // cannot honour) fail before the layers are built or the ONNX session opens.
    private static DiffSegOptions Validated(DiffSegOptions options)
    {
        options.Validate();
        return options;
    }

    #endregion

    #region Public Methods

    /// <summary>
    /// Runs a forward pass to produce per-pixel segmentation logits.
    /// </summary>
    /// <param name="input">Input image tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>Per-pixel class logits tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Extracts self-attention maps from diffusion layers and merges them
    /// to produce coherent semantic segments without any training labels.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return !_useNativeMode ? PredictOnnx(input) : Forward(input);
    }

    #endregion

    #region Private Methods

    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        if (!_paperDecoder) return base.Forward(input);
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        // DiffSeg has no learned decoder: the self-attention of the 1/8, 1/16 and 1/32 stages is aggregated,
        // iteratively merged and refined, and the merged maps are upsampled to the input resolution.
        var stages = StagedEncoder.Run(Layers, _stageEnds, input);
        var maps = DiffSegAttentionMerging.Forward(Engine, stages.Skip(1).ToList(), _numClasses, input.Shape[2], input.Shape[3]);
        return hasBatch ? maps : RemoveBatchDimension(maps);
    }

    /// <inheritdoc />
    /// <remarks>The segmentation step reads the encoder's features directly, so training runs the prediction graph.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    /// <remarks>The encoder's lazy layers are resolved from the input shape at construction.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
        if (!_paperDecoder) base.ResolveLazyLayerShapes();
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => !_paperDecoder ? base.GetNamedLayerActivations(input) : ObservedLayerActivations(input);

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
    /// Initializes the feature encoder. DiffSeg has no learned decoder.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates the layers that extract features. Their self-attention maps are aggregated,
    /// merged by KL divergence and read by non-maximum suppression (Tian et al. 2024), which needs no weights.
    /// </para>
    /// <para>
    /// The paper reads the self-attention probabilities of a frozen Stable Diffusion U-Net (16 attention layers at
    /// 1/8 to 1/64 resolution). The library has no such pretrained U-Net and this convolutional encoder has no
    /// attention layers, so the maps are the parameter-free self-attention softmax(FᵀF/√C) of its 1/8, 1/16 and 1/32
    /// stage features.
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
            var encoderLayers = LayerHelper<T>.CreateDiffSegEncoderLayers(
                _channels, _height, _width, _channelDims, _depths, _dropRate).ToList();
            _encoderLayerEnd = encoderLayers.Count;
            Layers.AddRange(encoderLayers);
            StagedEncoder.ResolveShapes(Layers, _encoderLayerEnd, new[] { _channels, _height, _width });
            _stageEnds = StageEnds(_depths);
            // No decoder layers: the paper's attention aggregation, merging and NMS have no weights.
            _paperDecoder = true;
        }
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

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Collects model metadata.
    /// </summary>
    /// <returns>Model metadata.</returns>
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
                { "ModelName", "DiffSeg" }, { "Description", "DiffSeg Unsupervised Semantic Segmentation" },
                { "InputHeight", _height }, { "InputWidth", _width }, { "InputChannels", _channels },
                { "NumClasses", _numClasses }, { "DropRate", _dropRate },
                { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    #endregion
}
