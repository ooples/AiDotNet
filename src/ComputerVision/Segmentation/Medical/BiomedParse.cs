using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Optimizers;
using AiDotNet.VisionLanguage.Interfaces;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// BiomedParse: Biomedical image parsing with text prompts.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Text-prompted biomedical image segmentation. Multi-modality biomedical parsing.
///
/// Common use cases:
/// - Text-prompted biomedical image segmentation
/// - Multi-modality biomedical parsing
/// - Detection and recognition in biomedical images
/// - Joint segmentation-detection-recognition
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Text-prompted segmentation for biomedical images
/// - Joint segmentation, detection, and recognition in one model
/// - Trained on 6M+ triples across 9 imaging modalities
/// - GPT-4 assisted harmonization of biomedical datasets
/// </para>
/// <para>
/// <b>Reference:</b> Zhao et al., "BiomedParse: a biomedical foundation model for image parsing of everything everywhere all at once", Nature Methods 2024.
/// </para>
/// <para>
/// <b>Architecture</b> (microsoft/BiomedParse, <c>biomedparse_inference.yaml</c>, built on SEEM): a Focal-L backbone
/// (<c>focal</c>, width 192, depths 2-2-18-2, 4 focal levels, post-norm with layer scale), X-Decoder's transformer-encoder
/// FPN pixel decoder (512 wide, 6 encoder layers) and the SEEM decoder (101 queries, 9 masked-attention layers, 512 wide,
/// joint visual-semantic space): 277,753,080 parameters as the reference builds them without its PubMedBERT text encoder.
/// Target names and text prompts are embedded by a supplied <see cref="ITextEncoder{T}"/> (PubMedBERT in the reference)
/// and projected into the joint space by the trained <c>lang_proj</c>; without an encoder each target's embedding is a
/// learned row of a class-embedding table. <see cref="SegmentWithText"/> grounds a prompt;
/// <see cref="SegmentationModelBase{T}.Predict"/> grounds every target name the same way and returns one mask's logits per
/// class <c>[K, H, W]</c>: the class embedding is the prompt's token in the grounding decoder and the best-matching
/// query's mask is taken, as the reference does. Training runs the same grounding decoder with the arg-max replaced by
/// the softmax over queries of their grounding scores; the default loss is the reference's binary cross-entropy plus
/// Dice on those masks.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a BiomedParse model for text-prompted biomedical segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.BinaryClassification,
///     inputHeight: 1024, inputWidth: 1024, inputDepth: 3, outputSize: 1);
/// var model = new BiomedParse&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new BiomedParse&lt;double&gt;(architecture,
///     options: new BiomedParseOptions { NumClasses = 1, DropRate = 0.1 });
///
/// // Or load a pre-trained ONNX model for multi-modality biomedical parsing
/// var onnxModel = new BiomedParse&lt;double&gt;(architecture, "biomedparse.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("BiomedParse: a Biomedical Foundation Model for Image Parsing of Everything Everywhere All at Once", "https://arxiv.org/abs/2405.12971", Year = 2024, Authors = "Zhao et al.")]
public partial class BiomedParse<T> : Common.MedicalSegmentationBase<T>
{
    private readonly BiomedParseOptions _options;


    /// <summary>
    /// The imaging modalities BiomedParse was trained on, passed to the base constructor.
    /// </summary>
    private static readonly string[] BiomedParseModalities =
        ["CT", "MRI_T1", "MRI_T2", "Xray", "Ultrasound", "Pathology", "Dermoscopy", "Fundus", "Microscopy"];

    #region Fields
    private SeemNetwork<T>? _network;
    private readonly ITextEncoder<T>? _textEncoder;
    #endregion

    #region Properties
    // SupportsTraining, NumClasses, InputHeight, InputWidth and IsOnnxMode are inherited from
    // SegmentationModelBase and say exactly the same thing.
    internal bool UseNativeMode => _useNativeMode;

    internal SeemNetwork<T>? NativeNetwork => _network;

    /// <summary>
    /// BiomedParse is a 2D slice model; it does not process volumes.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Overrides MedicalSegmentationBase's <c>true</c> default. Supports2D and SupportsFewShot
    /// already match the base's defaults and so are not re-declared.
    /// </para>
    /// </remarks>
    public override bool Supports3D => false;
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes BiomedParse in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function (default: binary cross-entropy plus Dice on the mask logits).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable BiomedParse model.
    /// </para>
    /// </remarks>
    // The shipped optional-argument constructor is kept (binary compatibility) beside the wider text-encoder one.
#pragma warning disable RS0027
    public BiomedParse(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        BiomedParseOptions? options = null)
        // The base resolves height/width/channels/numClasses/native-mode from the architecture,
        // defaults the loss to CrossEntropyWithLogitsLoss and stores the modality list - exactly
        // what the deleted lines did by hand. `optimizer` is passed straight through INCLUDING
        // null; the base's lazy CreateDefaultOptimizer() produces the same
        // `new AdamWOptimizer<...>(this)` default, which could never be written as a
        // base-constructor argument because `this` is unavailable there.
        : base(architecture, optimizer, lossFunction ?? MaskLoss(), (options ??= new BiomedParseOptions()).NumClasses, BiomedParseModalities)
    {
        _options = options; Options = _options;
        ApplyBiomedParseInputFallback(architecture);
        InitializeLayers();
    }
#pragma warning restore RS0027

    /// <summary>
    /// Initializes BiomedParse in native (trainable) mode with a text encoder for the target names and text prompts.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">The text encoder that embeds the target names and prompts (PubMedBERT in the reference).</param>
    /// <param name="optimizer">Gradient-based optimizer (null: AdamW).</param>
    /// <param name="lossFunction">Loss function (null: the model's default).</param>
    /// <param name="options">Optional model options; <see cref="BiomedParseOptions.ClassNames"/> names the targets.</param>
    public BiomedParse(NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction,
        BiomedParseOptions? options)
        : base(architecture, optimizer, lossFunction ?? MaskLoss(), (options ??= new BiomedParseOptions()).NumClasses, BiomedParseModalities)
    {
        _textEncoder = textEncoder ?? throw new ArgumentNullException(nameof(textEncoder));
        _options = options; Options = _options;
        ApplyBiomedParseInputFallback(architecture);
        InitializeLayers();
    }

    /// <summary>
    /// Re-applies BiomedParse's 1024x1024 fallback for architectures that carry no input geometry.
    /// </summary>
    /// <remarks>
    /// <para>
    /// SegmentationModelBase falls back to 512x512 when the architecture supplies no input height
    /// or width. BiomedParse's documented fallback is 1024x1024, so it is restored here for that
    /// unset case only - when the architecture does specify dimensions, the base's value already
    /// matches and nothing changes.
    /// </para>
    /// </remarks>
    private void ApplyBiomedParseInputFallback(NeuralNetworkArchitecture<T> architecture)
    {
        if (architecture.InputHeight <= 0) _height = 1024;
        if (architecture.InputWidth <= 0) _width = 1024;
    }

    /// <summary>
    /// Initializes BiomedParse in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained BiomedParse from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    // The shipped optional-argument constructor is kept (binary compatibility) beside the wider text-encoder one.
#pragma warning disable RS0027
    public BiomedParse(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        BiomedParseOptions? options = null)
        // The base's ONNX constructor already validates the path, sets ONNX mode, resolves the input
        // geometry, stores the modality list and opens the InferenceSession - the same lines this
        // used to repeat.
        : base(architecture, onnxModelPath, (options ??= new BiomedParseOptions()).NumClasses, BiomedParseModalities)
    {
        _options = options; Options = _options;
        ApplyBiomedParseInputFallback(architecture);
        InitializeLayers();
    }
#pragma warning restore RS0027
    #endregion

    #region Public Methods
    // PredictCore is inherited from SegmentationModelBase and dispatches to Forward / PredictOnnx
    // exactly as the deleted override did.

    #endregion

    #region Private Methods
    /// <summary>microsoft/BiomedParse db5c107 (v1), configs/biomed_seg_lang_v1.yaml:
    /// SOLVER.CLIP_GRADIENTS, CLIP_TYPE "full_model", CLIP_VALUE 5.0.</summary>
    private protected override double PaperGradientClipNorm => 5.0;

    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        var x = hasBatch ? input : AddBatchDimension(input);
        Tensor<T> masks;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            masks = Network.ClassGroundedMaskLogits(x, x.Shape[2], x.Shape[3], differentiable: false);
        return hasBatch ? masks : RemoveBatchDimension(masks);
    }

    /// <inheritdoc />
    /// <remarks>Training runs the same grounding decoder as <see cref="Forward"/>, with the arg-max over queries
    /// replaced by the softmax-weighted masks so the loss reaches every query.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_useNativeMode) return base.ForwardForTraining(input);
        bool hasBatch = input.Rank == 4;
        var x = hasBatch ? input : AddBatchDimension(input);
        var masks = Network.ClassGroundedMaskLogits(x, x.Shape[2], x.Shape[3], differentiable: true);
        return hasBatch ? masks : RemoveBatchDimension(masks);
    }

    /// <summary>The reference's mask loss: binary cross-entropy plus Dice on the mask logits.</summary>
    private static ILossFunction<T> MaskLoss() => new CompositeLossWithLogits<T>(
        (new BinaryCrossEntropyLoss<T>(), 1.0), (new DiceLoss<T>(), 1.0));

    /// <summary>The network's configuration, as the options select it.</summary>
    internal SeemConfiguration BuildConfiguration()
        => SeemConfiguration.ForOptions(FocalNetConfiguration.Large(), _height, _width, _channels, _numClasses,
            _options.ChannelDimensions, _options.StageDepths, _options.FocalLevels, _options.DecoderDimension, _options.NumQueries,
            _options.DecoderLayers, _options.PixelDecoderLayers, _options.AttentionHeads, _options.FeedForwardDimension,
            _textEncoder?.TextEmbeddingDimension, _options.DropRate, _options.ClassNames) with
        { GroundingUsesObjectQueries = true };   // seem_demo's ATTENTION_ARCH

    private SeemNetwork<T> Network => _network ?? throw new InvalidOperationException("BiomedParse loaded from ONNX has no native network.");

    /// <summary>Loads the reference's state dict (<see cref="SeemNetwork{T}.LoadTorchWeights"/>) into the native network.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);

        var onnxInput = CvTensorOps<T>.ToOnnxFloat(input);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "images";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) };
        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var result = CvTensorOps<T>.FromOnnxFloat(outputTensor);
        if (!hasBatch) result = RemoveBatchDimension(result);
        return result;
    }

    // AddBatchDimension and RemoveBatchDimension are inherited from SegmentationModelBase.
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
            throw new NotSupportedException("BiomedParse builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new SeemNetwork<T>(Engine, layers, BuildConfiguration(), Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        if (_textEncoder is not null) _network.EncodeVocabulary(_textEncoder, _options.ClassNames);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.IndexOf(_network.MaskFeatures) + 1;
    }

    /// <inheritdoc/>
    private protected override void OnNestedWeightsLoaded()
    {
        base.OnNestedWeightsLoaded();
        if (_network is not null && _textEncoder is not null) _network.EncodeVocabulary(_textEncoder, _options.ClassNames);
    }

    /// <inheritdoc />
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => _useNativeMode ? ObservedLayerActivations(input) : new Dictionary<string, Tensor<T>>();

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
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "BiomedParse" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };

    // Dispose is inherited from SegmentationModelBase, which already disposes the ONNX session.
    // BiomedParse owns no further unmanaged resources.
    #endregion

    #region IMedicalSegmentation Implementation
    // NumClasses, InputHeight, InputWidth, IsOnnxMode and Segment come from SegmentationModelBase.
    // SupportedModalities is supplied to the base constructor via BiomedParseModalities; Supports2D
    // (true) and SupportsFewShot (false) are MedicalSegmentationBase's defaults already, and
    // Supports3D is overridden to false alongside the other properties above.

    /// <summary>
    /// Segments the target a text prompt names in one image <c>[C, H, W]</c>, as BiomedParse's grounding inference does:
    /// the prompt's embedding in the joint space enters the decoder as a grounding token that self-attends with the object
    /// queries, and the query whose class embedding best matches the prompt gives the mask.
    /// </summary>
    /// <param name="image">The image <c>[C, H, W]</c> or <c>[1, C, H, W]</c>.</param>
    /// <param name="text">The prompt (for example "tumor in liver CT"). Without a text encoder it must be one of the
    /// class names (<see cref="BiomedParseOptions.ClassNames"/>, or "class i").</param>
    public MedicalSegmentationResult<T> SegmentWithText(Tensor<T> image, string text)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (string.IsNullOrWhiteSpace(text)) throw new ArgumentException("A text prompt is required.", nameof(text));
        if (!_useNativeMode) throw new NotSupportedException("BiomedParse loaded from ONNX takes no text prompt.");
        var x = image.Rank == 4 ? image : AddBatchDimension(image);
        if (x.Shape[0] != 1) throw new ArgumentException("BiomedParse grounds a prompt in one image.", nameof(image));
        int h = x.Shape[2], w = x.Shape[3];
        Tensor<T> probabilities;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            Tensor<T> projected;
            if (_textEncoder is not null)
            {
                projected = Network.EncodePrompt(_textEncoder, text);
            }
            else
            {
                var names = _options.ClassNames ?? Enumerable.Range(0, _numClasses).Select(i => $"class {i}").ToArray();
                int k = Array.FindIndex(names, n => string.Equals(n, text, StringComparison.OrdinalIgnoreCase));
                if (k < 0)
                    throw new ArgumentException($"Without a text encoder a text prompt names a class ({string.Join(", ", names)}).", nameof(text));
                projected = Network.ClassEmbedding(k);
            }
            var grounding = Network.DecodeGrounding(Network.Encode(Network.Resized(x)), projected);
            probabilities = Engine.Sigmoid(Network.BestQueryMask(grounding, Network.GroundingSimilarity(grounding, projected), h, w));
        }
        var values = probabilities.Contiguous().Cast<double>().ToArray();
        var labels = new double[values.Length];
        int area = 0; double confidence = 0;
        for (int p = 0; p < values.Length; p++)
        {
            if (values[p] <= 0.5) continue;
            labels[p] = 1; area++; confidence += values[p];
        }
        var structures = new List<SegmentedStructure>();
        if (area > 0) structures.Add(new SegmentedStructure { ClassId = 1, Name = text, VolumeOrArea = area, MeanConfidence = confidence / area });
        return new MedicalSegmentationResult<T>
        {
            Labels = new Tensor<double>(labels, new[] { h, w }).Cast<T>(),
            Probabilities = Engine.Reshape(probabilities, new[] { 1, h, w }),
            Structures = structures,
        };
    }

    /// <inheritdoc/>
    public override MedicalSegmentationResult<T> SegmentSlice(Tensor<T> slice)
    {
        // Each class's grounded mask is a sigmoid map; a pixel takes the most probable class above 0.5, else background (0).
        var logits = Predict(slice);
        var probabilities = Engine.Sigmoid(logits.Rank == 4 ? RemoveBatchDimension(logits) : logits);
        int classes = probabilities.Shape[0], h = probabilities.Shape[1], w = probabilities.Shape[2], hw = h * w;
        var values = probabilities.Contiguous().Cast<double>().ToArray();
        var labels = new double[hw];
        var area = new int[classes];
        var confidence = new double[classes];
        for (int p = 0; p < hw; p++)
        {
            int best = -1; double top = 0.5;
            for (int c = 0; c < classes; c++)
                if (values[c * hw + p] > top) { top = values[c * hw + p]; best = c; }
            if (best < 0) continue;
            labels[p] = best + 1;
            area[best]++;
            confidence[best] += top;
        }
        var structures = new List<SegmentedStructure>();
        for (int c = 0; c < classes; c++)
            if (area[c] > 0)
                structures.Add(new SegmentedStructure { ClassId = c + 1, Name = $"Class_{c + 1}", VolumeOrArea = area[c], MeanConfidence = confidence[c] / area[c] });
        return new MedicalSegmentationResult<T>
        {
            Labels = new Tensor<double>(labels, new[] { h, w }).Cast<T>(),
            Probabilities = probabilities,
            Structures = structures,
        };
    }
    public override MedicalSegmentationResult<T> SegmentVolume(Tensor<T> volume)
        => throw new NotSupportedException("BiomedParse does not support 3D volumetric segmentation. Use SegmentSlice for 2D slices.");

    /// <summary>
    /// Not supported: BiomedParse has no few-shot pathway.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Overridden rather than inherited so the BiomedParse-specific message is preserved verbatim.
    /// MedicalSegmentationBase's SegmentFewShot would also throw NotSupportedException here (since
    /// SupportsFewShot is false), but with a generic message.
    /// </para>
    /// </remarks>
    public override MedicalSegmentationResult<T> SegmentFewShot(Tensor<T> queryImage, Tensor<T> supportImages, Tensor<T> supportMasks)
        => throw new NotSupportedException("BiomedParse does not support few-shot segmentation. Use SegmentSlice for standard inference.");
    #endregion
}
