using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Models.Options;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.Semantic;

/// <summary>
/// ViT-CoMer: Vision Transformer with Convolutional Multi-scale Feature Interaction.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> ViT-CoMer is a hybrid model that combines a CNN branch with a Vision
/// Transformer branch, getting the best of both worlds. CNNs excel at capturing fine local details
/// (edges, textures), while transformers capture global context (relationships between distant objects).
/// By fusing them, ViT-CoMer produces segmentation maps with excellent boundary quality.
///
/// Common use cases:
/// - High-precision boundary segmentation (medical imaging, industrial inspection)
/// - Scene understanding where both local and global context matter
/// - Applications where ViTs alone miss fine details at object boundaries
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Parallel CNN and transformer branches with cross-branch feature interaction
/// - CNN branch provides multi-scale local features at each ViT stage
/// - Bidirectional feature interaction module fuses CNN and transformer features
/// - Improved boundary quality over pure ViT or pure CNN approaches
/// </para>
/// <para>
/// <b>Reference:</b> Xia et al., "ViT-CoMer: Vision Transformer with Convolutional Multi-scale
/// Feature Interaction for Dense Predictions", CVPR 2024.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a ViT-CoMer hybrid CNN-Transformer model for high-quality segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 150);
/// var model = new ViTCoMer&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new ViTCoMer&lt;double&gt;(architecture,
///     options: new ViTCoMerOptions { NumClasses = 150, DropRate = 0.1, ModelSize = ViTCoMerModelSize.Small });
///
/// // Or load a pre-trained ONNX model for inference
/// var onnxModel = new ViTCoMer&lt;double&gt;(architecture, "vitcomer.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("ViT-CoMer: Vision Transformer with Convolutional Multi-scale Feature Interaction for Dense Predictions", "https://arxiv.org/abs/2403.07392", Year = 2024, Authors = "Xia et al.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 6e-5, WeightDecay = 0.01, Beta1 = 0.9, Beta2 = 0.999,
                ReferenceBatchSize = 16,
                Source = "Official ADE20K UperNet segmentation config: AdamW, lr 6e-5, betas (0.9, 0.999), weight decay 0.01 "
                        + "(https://github.com/Traffic-X/ViT-CoMer/blob/main/segmentation/configs/ade20k/upernet_vit_comer_small_512_160k_ade20k.py#L50; "
                        + "the base config at #L48 is the same), batch size 16. The paper's lr 1e-4 / weight decay 0.05 is its COCO detection setting.")]
public partial class ViTCoMer<T> : Common.SemanticSegmentationBase<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Downsamples by 4, not the family's 32 - measured: [1,3,64,64] returns [1,C,16,16]. Its parallel
    /// CNN branch keeps far more spatial resolution than a plain /32 backbone.
    /// </remarks>
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => SpatialStrideContract(inputRank, 1);

    private readonly ViTCoMerOptions _options;

    #region Fields

    // Only ViT-CoMer's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from SemanticSegmentationBase -> SegmentationModelBase.
    private readonly ViTCoMerModelSize _modelSize;
    private readonly int _embedDim;
    private readonly int[] _cnnChannels;
    private readonly int _decoderDim;
    private readonly int[] _depths;
    private readonly double _dropRate;

    #endregion

    #region Properties

    // SupportsTraining and NumClasses are inherited from SegmentationModelBase and say exactly the
    // same thing, so re-declaring them here would only create two sources of one fact.
    internal bool UseNativeMode => _useNativeMode;
    internal ViTCoMerModelSize ModelSize => _modelSize;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance of ViT-CoMer in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW, as used in the paper).</param>
    /// <param name="lossFunction">Loss function (default: CrossEntropyLoss).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable ViT-CoMer model that runs CNN and transformer
    /// branches in parallel. The CNN branch captures local details while the transformer captures
    /// global context, and they exchange information through cross-branch interaction modules.
    /// </para>
    /// </remarks>
    public ViTCoMer(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        ViTCoMerOptions? options = null)
        : base(architecture, optimizer, lossFunction, Validated(options ??= new ViTCoMerOptions()).NumClasses)
    {
        _options = options;
        Options = _options;
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
        _modelSize = _options.ModelSize;
        _dropRate = _options.DropRate;

        (_embedDim, _cnnChannels, _depths, _decoderDim) = GetModelConfig(_options.ModelSize);

        InitializeLayers();
    }

    /// <summary>
    /// Creates ViT-CoMer's AdamW default (paper settings, learning rate from options) when the
    /// caller supplies no optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These are the exact hyper-parameters the constructor used to inline
    /// (<c>optimizer ?? new AdamWOptimizer&lt;...&gt;(this, ...)</c>). They live here because a
    /// base-constructor argument cannot reference <c>this</c>; the base resolves this lazily after
    /// construction, by which point <c>_options</c> is assigned.
    /// </para>
    /// </remarks>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
        => new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                // weight_decay=0.01 in the official ADE20K configs
                // (https://github.com/Traffic-X/ViT-CoMer/blob/main/segmentation/configs/ade20k/upernet_vit_comer_small_512_160k_ade20k.py#L50).
                WeightDecay = 0.01,
                Beta1 = 0.9,
                Beta2 = 0.999,
                UseAdaptiveLearningRate = false,
                // The official configs set no grad_clip (optimizer_config = dict(),
                // https://github.com/Traffic-X/ViT-CoMer/blob/main/segmentation/configs/_base_/schedules/schedule_160k.py#L3),
                // so the clip follows ViTCoMerOptions.MaxGradNorm, 0 (off) by default.
                EnableGradientClipping = _options.MaxGradNorm > 0,
                MaxGradientNorm = Math.Max(0.0, _options.MaxGradNorm)
            });

    /// <summary>
    /// Initializes a new instance of ViT-CoMer in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained ViT-CoMer for fast inference. Does not support training.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if file not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if ONNX load fails.</exception>
    public ViTCoMer(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ViTCoMerOptions? options = null)
        : base(architecture, onnxModelPath, Validated(options ??= new ViTCoMerOptions()).NumClasses)
    {
        _options = options;
        Options = _options;
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
        _modelSize = _options.ModelSize;
        _dropRate = _options.DropRate;

        (_embedDim, _cnnChannels, _depths, _decoderDim) = GetModelConfig(_options.ModelSize);

        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options (such as an IgnoreIndex this model
    // cannot honour) fail before the layers are built or the ONNX session opens.
    private static ViTCoMerOptions Validated(ViTCoMerOptions options)
    {
        options.Validate();
        return options;
    }

    #endregion

    #region Public Methods

    /// <summary>
    /// Runs a forward pass through the hybrid CNN-transformer model.
    /// </summary>
    /// <param name="input">Input image tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>Per-pixel class logits tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The image is processed through parallel CNN and transformer branches
    /// that exchange information, producing segmentation maps with excellent boundary quality.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return !_useNativeMode ? PredictOnnx(input) : Forward(input);
    }

    #endregion

    #region Private Methods

    private static (int EmbedDim, int[] CnnChannels, int[] Depths, int DecoderDim) GetModelConfig(
        ViTCoMerModelSize modelSize)
    {
        return modelSize switch
        {
            // Traffic-X/ViT-CoMer segmentation/configs/ade20k/upernet_vit_comer_*: every UperNet head is mmseg's
            // default 512 channels.
            ViTCoMerModelSize.Small => (384, [64, 128, 320, 512], [2, 2, 6, 2], 512),
            ViTCoMerModelSize.Base => (768, [64, 128, 320, 512], [2, 2, 6, 2], 512),
            ViTCoMerModelSize.Large => (1024, [96, 192, 384, 768], [2, 2, 6, 2], 512),
            _ => (384, [64, 128, 320, 512], [2, 2, 6, 2], 512)
        };
    }

    /// <summary>The pyramid widths and decode-head width of a size.</summary>
    internal static (int[] CnnChannels, int DecoderDim) HeadConfig(ViTCoMerModelSize size)
    {
        var (_, channels, _, decoder) = GetModelConfig(size);
        return (channels, decoder);
    }

    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var features = input;
        for (int i = 0; i < _encoderLayerEnd; i++) features = Layers[i].Forward(features);
        for (int i = _encoderLayerEnd; i < Layers.Count; i++) features = Layers[i].Forward(features);
        if (!hasBatch) features = RemoveBatchDimension(features);
        return features;
    }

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

    /// <summary>Adds a leading batch axis through a RECORDED reshape, so it stays on the autodiff tape.</summary>
    /// <remarks>
    /// <para>
    /// These deliberately SHADOW <c>SegmentationModelBase</c>'s versions rather than inheriting them, and
    /// that is load-bearing. The base copies raw spans into a freshly allocated tensor, which detaches the
    /// result from the tape; <c>Engine.Reshape</c> records the operation instead. This model trains -
    /// <see cref="Train"/> calls <c>TrainWithTape</c> - and <see cref="Forward"/> routes unbatched input
    /// through both helpers, so inheriting the copying versions would break the gradient chain and train
    /// nothing. VideoLISA and EfficientTAM carry the same shadowing for the same measured reason
    /// (zero-gradient failures in GradientFlow_ShouldBeNonZeroAndFinite).
    /// </para>
    /// </remarks>
    private new Tensor<T> AddBatchDimension(Tensor<T> tensor)
    {
        return Engine.Reshape(tensor, [1, tensor.Shape[0], tensor.Shape[1], tensor.Shape[2]]);
    }

    /// <summary>Drops the leading batch axis through a RECORDED reshape. See <see cref="AddBatchDimension"/>.</summary>
    private new Tensor<T> RemoveBatchDimension(Tensor<T> tensor)
    {
        int[] newShape = new int[tensor.Shape.Length - 1];
        for (int i = 0; i < newShape.Length; i++) newShape[i] = tensor.Shape[i + 1];
        return Engine.Reshape(tensor, newShape);
    }

    #endregion

    #region Abstract Implementation

    /// <summary>
    /// Initializes the hybrid CNN-transformer encoder and decoder layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates parallel CNN and transformer processing stages with
    /// cross-branch feature interaction, followed by a decoder for classification. ONNX mode
    /// skips layer creation.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            _encoderLayerEnd = _options.EncoderLayerCount ?? Architecture.Layers.Count;
        }
        else
        {
            Layers.Add(new ViTCoMerSegmentationLayer<T>(
                _channels, _height, _width, _embedDim, _cnnChannels, _depths,
                _decoderDim, _numClasses, _dropRate));
            _encoderLayerEnd = Layers.Count;
        }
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
                { "ModelName", "ViTCoMer" }, { "Description", "ViT-CoMer Hybrid CNN-Transformer Segmentation" },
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
