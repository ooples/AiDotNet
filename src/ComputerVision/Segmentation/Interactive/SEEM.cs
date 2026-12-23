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

namespace AiDotNet.ComputerVision.Segmentation.Interactive;

/// <summary>
/// SEEM: Segment Everything Everywhere All at Once.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Multi-modal interactive segmentation. Text-guided, click-guided, and box-guided segmentation.
///
/// Common use cases:
/// - Multi-modal interactive segmentation
/// - Text-guided, click-guided, and box-guided segmentation
/// - Referring expression segmentation
/// - Open-vocabulary segmentation
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Joint visual-semantic decoder for multi-modal prompts
/// - Supports text, point, box, and scribble prompts simultaneously
/// - Focal-Tiny or Focal-Large backbone
/// - Unified architecture for interactive + automatic segmentation
/// </para>
/// <para>
/// <b>Reference:</b> Zou et al., "Segment Everything Everywhere All at Once", NeurIPS 2023.
/// </para>
/// <para>
/// <b>Architecture</b> (UX-Decoder/Segment-Everything-Everywhere-All-At-Once, <c>seem_focalt_v1</c> / <c>seem_focall_v1</c>):
/// a FocalNet backbone (Focal-T: <c>focal_dw</c>, width 96, depths 2-2-6-2, 3 focal levels; Focal-L: width 192, depths
/// 2-2-18-2, 4 levels), X-Decoder's transformer-encoder FPN pixel decoder (512 wide, 6 encoder layers) and the SEEM
/// decoder (101 queries, 9 masked-attention layers, 512 wide, joint visual-semantic space with spatial-prompt queries).
/// Focal-T's network has 101,191,152 parameters as the reference builds it without its language encoder. Without a
/// prompt, <see cref="SegmentationModelBase{T}.Predict"/> runs X-Decoder's semantic inference: per class
/// <c>log Σ_q softmax(class_q)·sigmoid(mask_q)</c> at the input size. Points, boxes and masks are SEEM's visual
/// prompts: positive (and negative) points sample point tokens that SEEM's spatial queries attend to. The class names and
/// text prompts are embedded by a supplied <see cref="ITextEncoder{T}"/> (SEEM's UniCL language encoder in the
/// reference) and projected into the joint space by the trained <c>lang_proj</c>; without an encoder the class
/// embeddings are a learned table and a text prompt names one of the classes (<see cref="SegmentFromText"/>).
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a SEEM model for multi-modal interactive segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 150);
/// var model = new SEEM&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new SEEM&lt;double&gt;(architecture,
///     options: new SEEMOptions { NumClasses = 133, DropRate = 0.0, ModelSize = SEEMModelSize.Tiny });
///
/// // Or load a pre-trained ONNX model for text and click-guided segmentation
/// var onnxModel = new SEEM&lt;double&gt;(architecture, "seem.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Segment Everything Everywhere All at Once", "https://arxiv.org/abs/2304.06718", Year = 2023, Authors = "Zou et al.")]
public partial class SEEM<T> : Common.PromptableSegmentationBase<T>
{
    private readonly SEEMOptions _options;

    #region Fields
    private SEEMModelSize _modelSize;
    private readonly ITextEncoder<T>? _textEncoder;
    private Common.SeemNetwork<T>? _network;
    #endregion

    #region Properties
    // SupportsTraining, NumClasses, InputHeight, InputWidth and IsOnnxMode are inherited from
    // SegmentationModelBase and say exactly the same thing.
    internal bool UseNativeMode => _useNativeMode;
    internal SEEMModelSize ModelSize => _modelSize;
    internal Common.SeemNetwork<T>? NativeNetwork => _network;
    #endregion

    /// <summary>
    /// Creates SEEM's default optimizer: AdamW configured from the model's own options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Overriding the base's CreateDefaultOptimizer is how SEEM's option-driven learning rate and
    /// weight decay survive re-parenting. Resolution is lazy, so <c>_options</c> is already
    /// assigned by the time this runs.
    /// </para>
    /// <para>
    /// The gradient is clipped at <see cref="SEEMOptions"/>' MaxGradNorm, 5 by default: the official config clips
    /// the full model at norm 5
    /// (https://github.com/UX-Decoder/Segment-Everything-Everywhere-All-At-Once/blob/main/configs/seem/focall_unicl_lang_v1.yaml#L396-L400,
    /// applied in trainer/xdecoder_trainer.py#L145).
    /// </para>
    /// </remarks>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
        => new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                WeightDecay = _options.WeightDecay,
                EnableGradientClipping = _options.MaxGradNorm > 0,
                MaxGradientNorm = Math.Max(0.0, _options.MaxGradNorm),
            });

    #region Constructors
    /// <summary>
    /// Initializes SEEM in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function (default: CrossEntropyLoss).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable SEEM model.
    /// </para>
    /// </remarks>
    // The shipped optional-argument constructor is kept (binary compatibility) beside the wider text-encoder one.
#pragma warning disable RS0027
    public SEEM(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        SEEMOptions? options = null)
        // The base resolves height/width/channels/numClasses/native-mode from the architecture and
        // defaults the loss to CrossEntropyWithLogitsLoss - exactly what the deleted lines did by
        // hand. `optimizer` is passed straight through INCLUDING null; the base defaults it lazily
        // via CreateDefaultOptimizer(), overridden above to keep SEEM's option-driven AdamW. That
        // default could never be written as a base-constructor argument, because `this` is not
        // available in a constructor initializer.
        : base(architecture, optimizer, lossFunction, (options ??= new SEEMOptions()).NumClasses)
    {
        _options = options; Options = _options;
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
        _modelSize = _options.ModelSize;
        InitializeLayers();
    }
#pragma warning restore RS0027

    /// <summary>
    /// Initializes SEEM in native (trainable) mode with a text encoder for the class names and text prompts.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">The text encoder that embeds the class names and text prompts (SEEM's language encoder).</param>
    /// <param name="optimizer">Gradient-based optimizer (null: AdamW).</param>
    /// <param name="lossFunction">Loss function (null: the model's default).</param>
    /// <param name="options">Optional model options; <see cref="SEEMOptions.ClassNames"/> names the classes.</param>
    public SEEM(NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction,
        SEEMOptions? options)
        : base(architecture, optimizer, lossFunction, (options ??= new SEEMOptions()).NumClasses)
    {
        _textEncoder = textEncoder ?? throw new ArgumentNullException(nameof(textEncoder));
        _options = options; Options = _options;
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
        _modelSize = _options.ModelSize;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes SEEM in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained SEEM from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    // The shipped optional-argument constructor is kept (binary compatibility) beside the wider text-encoder one.
#pragma warning disable RS0027
    public SEEM(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        SEEMOptions? options = null)
        // The base's ONNX constructor already validates the path, sets ONNX mode, resolves the input
        // geometry and opens the InferenceSession - the same lines this used to repeat.
        : base(architecture, onnxModelPath, (options ??= new SEEMOptions()).NumClasses)
    {
        _options = options; Options = _options;
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
        _modelSize = _options.ModelSize;
        InitializeLayers();
    }
#pragma warning restore RS0027
    #endregion

    #region Private Methods
    /// <summary>The network's configuration, as the options select it.</summary>
    internal Common.SeemConfiguration BuildConfiguration()
    {
        var preset = _modelSize == SEEMModelSize.Large ? Common.FocalNetConfiguration.Large() : Common.FocalNetConfiguration.SeemTiny();
        return Common.SeemConfiguration.ForOptions(preset, _height, _width, _channels, _numClasses,
            _options.ChannelDimensions, _options.StageDepths, _options.FocalLevels, _options.DecoderDimension, _options.NumQueries,
            _options.DecoderLayers, _options.PixelDecoderLayers, _options.AttentionHeads, _options.FeedForwardDimension,
            _textEncoder?.TextEmbeddingDimension, _options.DropRate, _options.ClassNames);
    }

    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        var x = hasBatch ? input : AddBatchDimension(input);
        var scores = Network.SemanticLogScores(Network.Run(x), x.Shape[2], x.Shape[3]);
        return hasBatch ? scores : RemoveBatchDimension(scores);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => _useNativeMode ? Forward(input) : base.ForwardForTraining(input);

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        bool hasBatch = input.Rank == 4; if (!hasBatch) input = AddBatchDimension(input);
        var onnxInput = CvTensorOps<T>.ToOnnxFloat(input);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "images";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) };
        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();
        var result = CvTensorOps<T>.FromOnnxFloat(outputTensor);
        if (!hasBatch) result = RemoveBatchDimension(result); return result;
    }

    /// <inheritdoc />
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => _useNativeMode ? ObservedLayerActivations(input) : new Dictionary<string, Tensor<T>>();

    #endregion

    #region Abstract Implementation
    /// <summary>
    /// Builds SEEM's network: the FocalNet backbone, the pixel decoder and the SEEM decoder.
    /// </summary>
    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("SEEM builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new Common.SeemNetwork<T>(Engine, layers, BuildConfiguration(),
            Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        if (_textEncoder is not null) _network.EncodeVocabulary(_textEncoder, _options.ClassNames);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.IndexOf(_network.MaskFeatures) + 1;
    }

    /// <summary>
    /// Collects metadata describing this model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "SEEM" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "ModelSize", _modelSize.ToString() }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };

    // Dispose is inherited from SegmentationModelBase, which already disposes the ONNX session.
    #endregion

    #region IPromptableSegmentation Implementation
    [Scratch]
    private Tensor<T>? _imageProbabilities;

    [Scratch]
    private Common.SeemNetwork<T>.Features? _imageFeatures;

    /// <summary>The size of the image given to <see cref="SetImage"/>, before it was resized to the network's input:
    /// prompts are read in its pixels and masks are returned at its size.</summary>
    [Scratch]
    private int _promptHeight, _promptWidth;

    /// <inheritdoc/>
    /// <remarks>A text prompt is embedded by the supplied text encoder; without one it names a class
    /// (<see cref="SEEMOptions.ClassNames"/>, or "class i").</remarks>
    public override bool SupportsTextPrompts => _useNativeMode;

    /// <inheritdoc/>
    public override bool SupportsPointPrompts => _useNativeMode;

    /// <inheritdoc/>
    public override bool SupportsBoxPrompts => _useNativeMode;

    /// <inheritdoc/>
    public override bool SupportsMaskPrompts => _useNativeMode;

    /// <summary>
    /// Runs the backbone and pixel decoder once, caching the multi-scale features the visual prompts decode from, and
    /// returns the image's semantic scores <c>[K, H, W]</c> at the supplied image's size.
    /// </summary>
    protected override Tensor<T> EncodeImage(Tensor<T> image)
    {
        if (!_useNativeMode) return Predict(image);
        var x = image.Rank == 4 ? image : AddBatchDimension(image);
        if (x.Shape[0] != 1) throw new ArgumentException("SEEM is prompted on one image [C,H,W] or [1,C,H,W].", nameof(image));
        var c = Network.Configuration;
        var resized = x.Shape[2] == c.ImageHeight && x.Shape[3] == c.ImageWidth
            ? x : Engine.Interpolate(x, new[] { c.ImageHeight, c.ImageWidth }, InterpolateMode.Bilinear, false);
        int sourceHeight = x.Shape[2], sourceWidth = x.Shape[3];
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var features = Network.Encode(resized);
            var predictions = Network.Decode(features);
            var scores = RemoveBatchDimension(Network.SemanticLogScores(predictions[predictions.Count - 1], sourceHeight, sourceWidth));
            // Cached only once the image has encoded, so a failed SetImage leaves the previous image's state intact.
            _imageFeatures = features;
            _promptHeight = sourceHeight;
            _promptWidth = sourceWidth;
            return scores;
        }
    }

    /// <inheritdoc/>
    public override void SetImage(Tensor<T> image)
    {
        base.SetImage(image);
        var embedding = _imageEmbedding;
        if (embedding is not null)
            _imageProbabilities = Common.SegmentationTensorOps.SoftmaxAlongClassDim(embedding);
    }

    private Common.SeemNetwork<T> Network => _network ?? throw new InvalidOperationException("SEEM loaded from ONNX has no native network to prompt.");

    /// <summary>Loads the reference's state dict (<see cref="Common.SeemNetwork{T}.LoadTorchWeights"/>) into the native
    /// network.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    private Common.SeemNetwork<T>.Features PromptFeatures()
    {
        if (!_useNativeMode)
            throw new NotSupportedException("SEEM loaded from ONNX runs the exported model's prompt-free forward only.");
        EnsureImageSet();
        return _imageFeatures ?? throw new InvalidOperationException("Call SetImage before prompting.");
    }

    /// <summary>Decodes a visual prompt given as positive and negative points <c>(y, x)</c> normalized to [0, 1].</summary>
    private PromptedSegmentationResult<T> DecodePrompt(List<(double Y, double X)> positive, List<(double Y, double X)> negative)
    {
        var features = PromptFeatures();
        if (positive.Count == 0) throw new ArgumentException("The prompt marks no positive region.");
        Tensor<T> logits;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            logits = Network.Upsampled(Network.DecodeSpatial(features, positive, negative), _promptHeight, _promptWidth);
        return Common.SegmentationPostProcessing.PromptMasksFromScores(
            Engine.Reshape(logits, new[] { _promptHeight, _promptWidth }), _promptHeight, _promptWidth);
    }

    /// <summary>A pixel of the supplied image normalized as the reference normalizes a prompt mask's pixels:
    /// <c>(y / H, x / W)</c>.</summary>
    private (double Y, double X) Normalized(double x, double y)
        => (Math.Min(Math.Max(y / _promptHeight, 0), 1), Math.Min(Math.Max(x / _promptWidth, 0), 1));

    /// <summary>The supplied image's pixels a predicate selects, as normalized points (the reference's prompt-mask pixels
    /// divided by the image size).</summary>
    private List<(double Y, double X)> Pixels(Func<int, int, bool> selected)
    {
        var points = new List<(double, double)>();
        for (int y = 0; y < _promptHeight; y++)
            for (int x = 0; x < _promptWidth; x++)
                if (selected(y, x)) points.Add(((double)y / _promptHeight, (double)x / _promptWidth));
        return points;
    }

    /// <inheritdoc/>
    /// <remarks>Points are <c>[N, 2]</c> pixel <c>(x, y)</c> pairs of the supplied image; a label ≥ 0.5 marks a positive
    /// click, others negative.</remarks>
    public override PromptedSegmentationResult<T> SegmentFromPoints(Tensor<T> points, Tensor<T> labels)
    {
        if (points is null) throw new ArgumentNullException(nameof(points));
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        if (points.Rank != 2 || points.Shape[1] != 2 || points.Shape[0] == 0)
            throw new ArgumentException("Expected points [N, 2] with N ≥ 1.", nameof(points));
        int n = points.Shape[0];
        if (labels.Rank != 1 || labels.Shape[0] != n)
            throw new ArgumentException($"Expected labels [{n}], one per point.", nameof(labels));
        PromptFeatures();
        var positive = new List<(double Y, double X)>();
        var negative = new List<(double Y, double X)>();
        var xy = points.Contiguous().Cast<double>().ToArray();
        var marks = labels.Contiguous().Cast<double>().ToArray();
        for (int i = 0; i < n; i++)
            (marks[i] >= 0.5 ? positive : negative).Add(Normalized(xy[2 * i], xy[2 * i + 1]));
        return DecodePrompt(positive, negative);
    }

    /// <inheritdoc/>
    /// <remarks>SEEM turns a box into a mask prompt: every image pixel inside the box is a positive point.</remarks>
    public override PromptedSegmentationResult<T> SegmentFromBox(Tensor<T> box)
    {
        if (box is null) throw new ArgumentNullException(nameof(box));
        if (box.Length != 4) throw new ArgumentException("A box is four values: x0, y0, x1, y1.", nameof(box));
        PromptFeatures();
        double x0 = NumOps.ToDouble(box[0]), y0 = NumOps.ToDouble(box[1]), x1 = NumOps.ToDouble(box[2]), y1 = NumOps.ToDouble(box[3]);
        var positive = Pixels((y, x) => x >= x0 && x <= x1 && y >= y0 && y <= y1);
        if (positive.Count == 0) positive.Add(Normalized((NumOps.ToDouble(box[0]) + NumOps.ToDouble(box[2])) / 2, (NumOps.ToDouble(box[1]) + NumOps.ToDouble(box[3])) / 2));
        return DecodePrompt(positive, new List<(double Y, double X)>());
    }

    /// <inheritdoc/>
    /// <remarks>The mask <c>[H, W]</c> (any size) is resized to the supplied image (nearest); every pixel it marks
    /// positive (value &gt; 0) is a positive point, as the reference reads a mask prompt.</remarks>
    public override PromptedSegmentationResult<T> SegmentFromMask(Tensor<T> mask)
    {
        if (mask is null) throw new ArgumentNullException(nameof(mask));
        if (mask.Rank != 2 || mask.Shape[0] == 0 || mask.Shape[1] == 0)
            throw new ArgumentException("Expected a non-empty mask [H, W].", nameof(mask));
        PromptFeatures();
        int mh = mask.Shape[0], mw = mask.Shape[1], ph = _promptHeight, pw = _promptWidth;
        var resized = mh == ph && mw == pw ? mask
            : Engine.Interpolate(Engine.Reshape(mask, new[] { 1, 1, mh, mw }), new[] { ph, pw }, InterpolateMode.Nearest, false);
        var values = resized.Contiguous().Cast<double>().ToArray();
        return DecodePrompt(Pixels((y, x) => values[y * pw + x] > 0), new List<(double Y, double X)>());
    }

    /// <summary>
    /// Segments the region a text prompt refers to in the image given to <see cref="PromptableSegmentationBase{T}.SetImage"/>,
    /// as SEEM's grounding inference does: the prompt's embedding in the joint space enters the decoder as a grounding
    /// token beside a copy of the object queries, and the grounding query whose class embedding best matches the prompt
    /// gives the mask.
    /// </summary>
    /// <param name="text">The prompt. Without a text encoder it must be one of the class names.</param>
    public PromptedSegmentationResult<T> SegmentFromText(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) throw new ArgumentException("A text prompt is required.", nameof(text));
        var features = PromptFeatures();
        Tensor<T> mask;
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
            var grounding = Network.DecodeGrounding(features, projected);
            mask = Network.BestQueryMask(grounding, Network.GroundingSimilarity(grounding, projected), _promptHeight, _promptWidth);
        }
        return Common.SegmentationPostProcessing.PromptMasksFromScores(mask, _promptHeight, _promptWidth);
    }

    /// <inheritdoc/>
    public override List<PromptedSegmentationResult<T>> SegmentEverything()
    {
        var features = Common.SegmentationPostProcessing.PromptFeatures(
            _imageEmbedding ?? Predict(new Tensor<T>([_channels, _height, _width])));
        var probs = _imageProbabilities ?? Common.SegmentationTensorOps.SoftmaxAlongClassDim(features);
        return Common.SegmentationPostProcessing.SegmentEveryClass(features, probs);
    }
    #endregion
}
