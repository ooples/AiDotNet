using System.IO;
using AiDotNet.Attributes;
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
/// SED: A Simple Encoder-Decoder for open-vocabulary semantic segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Simple and efficient open-vocabulary segmentation. Category-adaptive prompting.
///
/// Common use cases:
/// - Simple and efficient open-vocabulary segmentation
/// - Category-adaptive prompting
/// - Cross-dataset generalization
/// - Balanced accuracy-efficiency open-vocab segmentation
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Simple encoder-decoder with hierarchical CLIP features
/// - Category-adaptive prompt generation
/// - Lightweight decoder head for open-vocabulary prediction
/// - Competitive accuracy with minimal architectural overhead
/// </para>
/// <para>
/// <b>Reference:</b> Xie et al., "SED: A Simple Encoder-Decoder for Open-Vocabulary Semantic Segmentation", arXiv 2024.
/// </para>
/// <para>
/// <b>Implementation status:</b> this class does not build the architecture described above. This note describes its
/// default native layers; layers supplied through <c>Architecture.Layers</c>, or an ONNX model, run in their place
/// and are whatever the caller provides. The default layers are the library's shared convolutional segmentation
/// baseline: strided convolution stages with normalization and
/// ReLU, followed by a small convolutional head that predicts a per-pixel embedding (not class logits). Several segmentation
/// classes use this same network, so it trains and predicts as a dense segmentation CNN but has none of this
/// paper's specific components (such as transformer attention, mask queries, state-space blocks or prompt
/// encoders), its receptive field is bounded by its convolutions, and the paper's published checkpoints do not
/// load into it.
/// After the head, <c>ClassifyPixels</c> scores each pixel embedding against the embeddings of the requested class names from the text
/// encoder (cosine similarity over a temperature), so the predicted classes follow the text supplied at run time.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a SED model for simple open-vocabulary segmentation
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
/// var model = new SED&lt;double&gt;(architecture, textEncoder);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new SED&lt;double&gt;(architecture, textEncoder,
///     options: new SEDOptions { NumClasses = 150, DropRate = 0.1 });
///
/// // Or load a pre-trained ONNX model for category-adaptive segmentation
/// var onnxModel = new SED&lt;double&gt;(architecture, "sed.onnx", textEncoder, options: null);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SED: A Simple Encoder-Decoder for Open-Vocabulary Semantic Segmentation", "https://arxiv.org/abs/2311.15537", Year = 2024, Authors = "Xie et al.")]
public partial class SED<T> : Common.OpenVocabSegmentationBase<T>
{
    private readonly SEDOptions _options;

    #region Fields
    // Only SED's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from OpenVocabSegmentationBase -> SegmentationModelBase.
    private readonly int[] _channelDims;
    private readonly int _decoderDim;
    private readonly int[] _depths;
    private readonly double _dropRate;
    #endregion

    #region Properties
    // SupportsTraining, NumClasses, InputHeight, InputWidth, IsOnnxMode, MaxCategories and
    // MaxPromptLength are all inherited and say exactly the same thing.
    internal bool UseNativeMode => _useNativeMode;
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes SED in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">CLIP-style text encoder whose embeddings the pixel embeddings are scored against; the decoder emits embeddings of its TextEmbeddingDimension.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function (default: CrossEntropyLoss).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable SED model.
    /// </para>
    /// </remarks>
    public SED(NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        SEDOptions? options = null)
        // The base resolves height/width/channels/numClasses/native-mode from the architecture and
        // defaults `optimizer` lazily via CreateDefaultOptimizer(), so null is passed straight through.
        : base(architecture, optimizer, lossFunction, textEncoder, Validated(options ??= new SEDOptions()))
    {
        _options = options; Options = _options;
        // SED's own fallback input geometry is 640x640, not the base's 512.
        if (architecture.InputHeight <= 0) _height = 640;
        if (architecture.InputWidth <= 0) _width = 640;
        _dropRate = _options.DropRate;
        _channelDims = [64, 128, 320, 512];
        _depths = [2, 2, 4, 2];
        _decoderDim = 256;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes SED in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">CLIP-style text encoder whose embeddings the pixel embeddings are scored against; the decoder emits embeddings of its TextEmbeddingDimension.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Model options, or <c>null</c> for the defaults.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained SED from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public SED(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ITextEncoder<T> textEncoder,
        SEDOptions? options)
        // The base validates the path, sets ONNX mode, resolves the input geometry and opens the
        // InferenceSession.
        : base(architecture, onnxModelPath, textEncoder, Validated(options ??= new SEDOptions()), maxCategories: 256, maxPromptLength: 77)
    {
        _options = options; Options = _options;
        // SED's own fallback input geometry is 640x640, not the base's 512.
        if (architecture.InputHeight <= 0) _height = 640;
        if (architecture.InputWidth <= 0) _width = 640;
        _dropRate = _options.DropRate;
        _channelDims = [64, 128, 320, 512];
        _depths = [2, 2, 4, 2];
        _decoderDim = 256;
        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options (such as an IgnoreIndex this model
    // cannot honour) fail before the layers are built or the ONNX session opens.
    private static SEDOptions Validated(SEDOptions options)
    {
        options.Validate();
        return options;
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
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? Forward(input) : ClassifyPixels(PredictOnnx(input));

    #endregion

    #region Private Methods
    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4; if (!hasBatch) input = AddBatchDimension(input);
        var features = input;
        for (int i = 0; i < _encoderLayerEnd; i++) features = Layers[i].Forward(features);
        for (int i = _encoderLayerEnd; i < Layers.Count; i++) features = Layers[i].Forward(features);
        features = ClassifyPixels(features);
        if (!hasBatch) features = RemoveBatchDimension(features); return features;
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
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        { Layers.AddRange(Architecture.Layers); _encoderLayerEnd = Architecture.Layers.Count / 2; }
        else
        {
            var encoderLayers = LayerHelper<T>.CreateSEDEncoderLayers(_channels, _height, _width, _channelDims, _depths, _dropRate).ToList();
            _encoderLayerEnd = encoderLayers.Count; Layers.AddRange(encoderLayers);
            int fH = _height / 32, fW = _width / 32;
            var decoderLayers = LayerHelper<T>.CreateSEDDecoderLayers(_channelDims[^1], _decoderDim, TextEmbeddingDimension, fH, fW);
            Layers.AddRange(decoderLayers);
        }
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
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
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "SED" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };
    #endregion

    // SegmentWithText and SegmentWithPrompt come from OpenVocabSegmentationBase: they score the
    // decoder's pixel embeddings against CLIP text embeddings of the names (cosine / temperature).

    /// <summary>
    /// SED scores each name with its own sigmoid: it trains the cost map with binary cross-entropy and
    /// reads it as <c>outputs.sigmoid()</c> at inference, so a name's score is its mean sigmoid over the pixels it wins.
    /// </summary>
    internal override bool ScoresNamesIndependently => true;
}
