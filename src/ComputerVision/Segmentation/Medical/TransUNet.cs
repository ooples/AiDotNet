using System.IO;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// TransUNet: Transformers make strong encoders for medical segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Multi-organ segmentation from CT scans. Cardiac segmentation from MRI.
///
/// Common use cases:
/// - Multi-organ segmentation from CT scans
/// - Cardiac segmentation from MRI
/// - Medical image analysis requiring global context
/// - Hybrid CNN-Transformer medical segmentation
/// </para>
/// <para>
/// <b>Architecture</b> (Beckschen/TransUNet <c>VisionTransformer</c> with the R50-ViT-B_16 or R50-ViT-L_16 hybrid): a
/// ResNetV2 stem (weight-standardized convolutions, GroupNorm, root plus three blocks of 3, 4 and 9 bottleneck units)
/// reduces the image 16 times; a 1x1 patch embedding, learned position embeddings and a pre-norm ViT (12 layers of
/// width 768 for Base, 24 of width 1024 for Large) model the whole map; the cascaded upsampler reshapes the tokens back
/// to a map and upsamples four times (bilinear, <c>align_corners=True</c>), concatenating the CNN's stride-8, stride-4
/// and stride-2 maps, before a 3x3 convolution gives the class logits at the input resolution. A one-channel image is
/// repeated to three channels, as the reference does. The network is built for the architecture's image size (sides
/// rounded up to multiples of 16; 224 in the paper); an image of another size is resized to it and the logits are resized
/// back, as the reference's inference does.
/// </para>
/// <para>
/// <b>Training defaults</b> are the paper's: the loss is <c>0.5 · cross-entropy + 0.5 · Dice</c> (the reference's
/// <c>DiceLoss</c> on the softmax, averaged over all classes) and the optimizer is SGD with momentum 0.9, learning rate
/// 0.01, weight decay 1e-4 and the poly schedule with power 0.9. Pass a loss or an optimizer to the constructor to
/// change them. The transformer widths can be reduced through <see cref="TransUNetOptions"/>.
/// </para>
/// <para>
/// <b>Reference:</b> Chen et al., "TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation", arXiv 2021.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a TransUNet model for multi-organ CT segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 1, outputSize: 9);
/// var model = new TransUNet&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new TransUNet&lt;double&gt;(architecture,
///     options: new TransUNetOptions { NumClasses = 9, DropRate = 0.1, ModelSize = TransUNetModelSize.Base });
///
/// // Or load a pre-trained ONNX model for cardiac MRI segmentation
/// var onnxModel = new TransUNet&lt;double&gt;(architecture, "transunet.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Healthcare)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation", "https://arxiv.org/abs/2102.04306", Year = 2021, Authors = "Jieneng Chen, Yongyi Lu, Qihang Yu, Xiangde Luo, Ehsan Adeli, Yan Wang, Le Lu, Alan L. Yuille, Yuyin Zhou")]
[PaperOptimizer(OptimizerKind.SgdMomentum, LearningRate = 1e-2, Momentum = 0.9, WeightDecay = 1e-4,
                Schedule = LearningRateSchedulerType.Polynomial, DecayRate = 0.9, MinLearningRate = 0,
                Source = "Chen et al. 2021, Sec. 4.1 and Beckschen/TransUNet trainer.py: SGD with momentum 0.9, learning rate 0.01, weight decay 1e-4, and lr = base_lr * (1 - iter / max_iterations)^0.9.")]
public partial class TransUNet<T> : Common.MedicalSegmentationBase<T>
{
    private readonly TransUNetOptions _options;

    #region Fields
    // Only TransUNet's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from MedicalSegmentationBase -> SegmentationModelBase.
    private static readonly string[] ModalitiesSupported = ["CT", "MRI_T1"];
    private readonly TransUNetModelSize _modelSize;
    private TransUNetNetwork<T>? _network;
    #endregion

    #region Properties
    // SupportsTraining, NumClasses, InputHeight, InputWidth, IsOnnxMode, Segment, SupportedModalities,
    // Supports2D and SupportsFewShot are all supplied identically by the base.
    internal bool UseNativeMode => _useNativeMode;
    internal TransUNetModelSize ModelSize => _modelSize;

    /// <summary>The paper's network (native mode).</summary>
    internal TransUNetNetwork<T> Network => _network ?? throw new InvalidOperationException("TransUNet has no native network in ONNX mode.");

    /// <summary>TransUNet is a 2D model; volumetric input is not supported.</summary>
    public override bool Supports3D => false;
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes TransUNet in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: the paper's SGD recipe).</param>
    /// <param name="lossFunction">Loss function (default: the paper's 0.5 · cross-entropy + 0.5 · Dice).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable TransUNet model.
    /// </para>
    /// </remarks>
    public TransUNet(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        TransUNetOptions? options = null)
        // `optimizer` is passed straight through - INCLUDING null. The base resolves the default
        // AdamW lazily via CreateDefaultOptimizer(), which a base-constructor argument cannot do.
        : base(architecture, optimizer, Common.IgnoreIndexMaskedLoss<T>.Apply(lossFunction, (options = Checked(options)).IgnoreIndex, 2) ?? DefaultTrainingLoss(options),
            options.NumClasses, ModalitiesSupported)
    {
        // The model keeps a validated copy of the caller's options and reports that copy.
        _options = options; Options = _options;
        AiDotNet.Models.CloneEngine.KeepAsBuilt(_options);
        _modelSize = _options.ModelSize;
        // TransUNet defaults to 224x224, not the base's 512x512, so the geometry fallback stays here.
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 224;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 224;
        InitializeLayers();
    }

    // A validated copy of the caller's options.
    private static TransUNetOptions Checked(TransUNetOptions? options)
    {
        var copy = new TransUNetOptions(options ?? new TransUNetOptions());
        copy.Validate();
        return copy;
    }

    // The paper's 0.5 · CE + 0.5 · Dice; a single-class model has no softmax to train, so it keeps the base's default.
    private static ILossFunction<T>? DefaultTrainingLoss(TransUNetOptions options)
        => options.NumClasses >= 2 ? new TransUNetDiceCrossEntropyLoss<T>(options.NumClasses, options.IgnoreIndex) : null;

    /// <summary>
    /// Initializes TransUNet in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained TransUNet from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public TransUNet(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TransUNetOptions? options = null)
        // The base validates the path, sets ONNX mode, resolves the input geometry and opens the
        // InferenceSession - the same twenty lines this used to repeat.
        : base(architecture, onnxModelPath, (options = Checked(options)).NumClasses, ModalitiesSupported)
    {
        // The model keeps a validated copy of the caller's options and reports that copy.
        _options = options; Options = _options;
        AiDotNet.Models.CloneEngine.KeepAsBuilt(_options);
        _modelSize = _options.ModelSize;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 224;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 224;
        InitializeLayers();
    }
    #endregion

    #region Public Methods
    /// <summary>
    /// Runs a forward pass to produce segmentation logits.
    /// </summary>
    /// <param name="input">The input tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>Segmentation logits tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pass an image to get a per-pixel class prediction map.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? Forward(input) : PredictOnnx(input);

    /// <inheritdoc/>
    /// <remarks>A single image's class-index mask <c>[H, W]</c> gains the batch axis with the image, and class indices
    /// must name a class (<c>[0, classes)</c>): the loss one-hots them, so any other value would silently become an
    /// all-background target.</remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
    {
        var (preparedInput, preparedTarget) = base.PrepareTrainingPair(input, target, draw);
        if (preparedTarget is null || preparedInput.Rank != 4) return (preparedInput, preparedTarget);
        if (preparedTarget.Rank == 2 && preparedInput.Shape[0] == 1)
            preparedTarget = Engine.Reshape(preparedTarget, new[] { 1, preparedTarget.Shape[0], preparedTarget.Shape[1] });
        // With one class the mask [B, H, W] is that class's foreground, not class indices.
        if (_numClasses > 1 && Common.SegmentationTargets.IsClassLabels(preparedTarget, 2, _numClasses))
            Common.SegmentationTargets.ValidateClassLabels(preparedTarget, _numClasses, nameof(target),
                _options.IgnoreIndex);
        return (preparedInput, preparedTarget);
    }

    #endregion

    #region Private Methods
    /// <summary>The network configuration the options select.</summary>
    internal TransUNetConfiguration BuildConfiguration()
    {
        // The network needs sides that are multiples of 16; others round up, and Forward resizes to them.
        int height = (Math.Max(_height, 16) + 15) / 16 * 16, width = (Math.Max(_width, 16) + 15) / 16 * 16;
        var preset = _modelSize == TransUNetModelSize.Large
            ? TransUNetConfiguration.Large(height, width, _numClasses, _options.DropRate)
            : TransUNetConfiguration.Base(height, width, _numClasses, _options.DropRate);
        return preset with
        {
            InputChannels = _channels == 1 ? 3 : _channels,
            Hidden = _options.HiddenSize ?? preset.Hidden,
            Depth = _options.TransformerLayers ?? preset.Depth,
            Heads = _options.AttentionHeads ?? preset.Heads,
            MlpDim = _options.MlpSize ?? preset.MlpDim,
        };
    }

    /// <summary>Loads a Beckschen/TransUNet <c>VisionTransformer</c> state dict.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    /// <inheritdoc />
    /// <remarks>The class logits <c>[B, classes, H, W]</c> (or <c>[classes, H, W]</c>) at the image's size.</remarks>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        // Like the reference's test_single_volume, an image of another size is resized to the network's and the logits are
        // resized back (bilinearly here, so the result stays differentiable).
        int height = input.Shape[2], width = input.Shape[3];
        var c = Network.Configuration;
        bool resize = height != c.ImageHeight || width != c.ImageWidth;
        if (resize) input = Engine.Interpolate(input, new[] { c.ImageHeight, c.ImageWidth }, InterpolateMode.Bilinear, false);
        var output = Network.Forward(input);
        if (resize) output = Engine.Interpolate(output, new[] { height, width }, InterpolateMode.Bilinear, false);
        return hasBatch ? output : RemoveBatchDimension(output);
    }

    /// <summary>The native output has the input's resolution already; an ONNX export's logits are resampled as before.</summary>
    private protected override bool ResamplesToInputResolution => !_useNativeMode;

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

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

    // AddBatchDimension / RemoveBatchDimension are inherited from SegmentationModelBase; the copies
    // that used to live here were line-for-line identical apart from the base's extra rank guards.
    #endregion

    #region Abstract Implementation
    /// <summary>
    /// Initializes the encoder and decoder layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In native mode, builds the neural network layers.
    /// In ONNX mode, no layers are created.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("TransUNet builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new TransUNetNetwork<T>(Engine, layers, BuildConfiguration());
        _network.Initialize(Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.IndexOf(_network.ConvMore.Conv);
    }

    // UpdateParameters folded one enumeration the base already folds. Removed under AIDN082.
    /// <summary>
    /// Collects metadata describing this model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns a summary for saving or display.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "TransUNet" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "ModelSize", _modelSize.ToString() }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };

    // Dispose is inherited: SegmentationModelBase already disposes _onnxSession and flips _disposed,
    // and TransUNet owns no other unmanaged resource.
    #endregion

    #region IMedicalSegmentation Implementation
    /// <summary>Segments a single 2D medical slice.</summary>
    public override MedicalSegmentationResult<T> SegmentSlice(Tensor<T> slice)
    {
        var output = Predict(slice);
        var labels = Common.SegmentationTensorOps.ArgmaxAlongClassDim(output);
        var probs = Common.SegmentationTensorOps.SoftmaxAlongClassDim(output);
        var structures = Common.SegmentationStructureStatistics.Summarize(labels, probs);
        return new MedicalSegmentationResult<T> { Labels = labels, Probabilities = probs, Structures = structures };
    }
    /// <inheritdoc/>
    public override MedicalSegmentationResult<T> SegmentVolume(Tensor<T> volume)
        => throw new NotSupportedException("TransUNet does not support 3D volumetric segmentation. Use SegmentSlice for 2D slices.");

    /// <inheritdoc/>
    public override MedicalSegmentationResult<T> SegmentFewShot(
        Tensor<T> queryImage, Tensor<T> supportImages, Tensor<T> supportMasks)
        => throw new NotSupportedException("TransUNet does not support few-shot segmentation. Use SegmentSlice for standard inference.");
    #endregion
}
