using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Interactive;

/// <summary>
/// SegGPT: Segmenting Everything In Context via in-context learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> SegGPT segments an image from one example: you give it an example image together with its
/// mask (the prompt) and a new image (the query), and it paints the matching mask for the query. It needs no
/// fine-tuning for new kinds of objects; the colours of the example mask say what to segment.
/// </para>
/// <para>
/// <b>Architecture</b> (baaivision/Painter <c>SegGPT</c>, as HuggingFace's <c>SegGptForImageSegmentation</c> ports it;
/// the defaults are the published ViT-L): the prompt image stacked over the query image is one 896x448 canvas and the
/// prompt mask stacked over itself a second; both are cut into 16x16 patches by one convolution, and the mask canvas'
/// second half of patches is replaced by a learned mask token. Segment, position (the 224-pixel pretraining table,
/// bicubically resized) and type tokens are added, and the two streams run through 24 pre-norm ViT layers (1024 wide,
/// 16 heads, 4096-wide GELU MLPs, global attention with decomposed relative positions); after layer 2 they are averaged
/// into one. Layers 5, 11, 17 and 23, each through the final LayerNorm, are concatenated and decoded by a linear layer
/// to 16x16x64 patches, a 3x3 convolution, a channel LayerNorm, GELU and a 1x1 convolution to a 3-channel canvas whose
/// bottom half is the query's predicted mask.
/// </para>
/// <para>
/// <b>Inputs.</b> <see cref="NeuralNetworkBase{T}.Predict"/> takes the canvases directly: <c>[B, 6, H, W]</c> is the
/// image canvas (channels 0-2: prompt image over query image) followed by the mask canvas (channels 3-5: prompt mask
/// over anything, since its masked half is never read); <c>[B, 3, H, W]</c> is an image canvas alone, segmented with an
/// all-zero prompt mask. The output is the predicted canvas <c>[B, 3, H, W]</c>. A canvas of another size is resized
/// (bilinearly) to the configured one (the architecture's input size, 896x448 when unset) and the prediction back.
/// <see cref="SegmentInContext"/> builds the canvases from a query, a prompt image and a prompt mask. Images and masks
/// are in the network's input space (the official processor normalizes both with the ImageNet mean and deviation).
/// </para>
/// <para>
/// <b>Training</b> follows the paper's in-context painting: <c>Train(images, masks)</c> takes the image canvas and the
/// target mask canvas (prompt mask over the query's mask, <c>[B, 3, H, W]</c>, or one channel repeated to three); the
/// target is also the network's mask stream, whose masked half is replaced by the mask token, and the default loss is
/// the smooth-L1 (β = 0.01) over the masked patches (<c>SegGptLoss</c>). A 6-channel input brings its own mask stream.
/// </para>
/// <para>
/// <b>Reference:</b> Wang et al., "SegGPT: Segmenting Everything In Context", ICCV 2023.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // A SegGPT ViT-L over the paper's 896x448 canvas (prompt over query, each 448x448)
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.ImageSegmentation,
///     inputHeight: 896, inputWidth: 448, inputDepth: 3, outputSize: 3);
/// var model = new SegGPT&lt;float&gt;(architecture);
/// // The query's mask [3, h, w] from one example pair
/// var mask = model.SegmentInContext(queryImage, promptImage, promptMask);
///
/// // Or load a pre-trained ONNX model for example-guided segmentation
/// var onnxModel = new SegGPT&lt;float&gt;(architecture, "seggpt.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SegGPT: Segmenting Everything In Context", "https://arxiv.org/abs/2304.03284", Year = 2023, Authors = "Wang et al.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, WeightDecay = 0.05,
                ReferenceBatchSize = 2048, WarmupFraction = 0.2, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Wang et al. 2023, Sec. 4: AdamW with a cosine schedule, base learning rate 1e-4, weight decay 0.05, batch size 2048, and a 1.8K warm-up over a 9K iteration run, which is the 20% declared here rather than a step count fixed to that run.")]
[PreprocessesInput("The canvas is cut into patch tokens, and Layers[0] holds the token that takes a hidden mask patch's place.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features)]
public partial class SegGPT<T> : Common.PromptableSegmentationBase<T>
{
    private readonly SegGPTOptions _options;

    #region Fields
    // _height, _width, _channels, _numClasses, _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and
    // _encoderLayerEnd come from PromptableSegmentationBase -> SegmentationModelBase, as do _imageEmbedding and _imageSet.
    private SegGPTNetwork<T>? _network;
    private Random _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);
    #endregion

    #region Properties
    internal bool UseNativeMode => _useNativeMode;
    internal SegGPTModelSize ModelSize => _options.ModelSize;

    /// <summary>The paper's network (native mode).</summary>
    internal SegGPTNetwork<T> Network => _network ?? throw new InvalidOperationException("SegGPT has no native network in ONNX mode.");
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes SegGPT in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture; its input height and width are the canvas size
    /// (prompt over query; 896x448 when unset).</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function (default: the paper's smooth-L1 over the painted patches).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable SegGPT model.
    /// </para>
    /// </remarks>
    public SegGPT(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        SegGPTOptions? options = null)
        : base(architecture, optimizer, ResolveLoss(lossFunction, options ??= new SegGPTOptions()), options.NumClasses)
    {
        _options = new SegGPTOptions(options);
        _patchSize = _options.PatchSize;
        Options = _options;
        ApplyCanvasFallback(architecture);
        InitializeLayers();
    }

    /// <summary>
    /// Initializes SegGPT in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained SegGPT from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public SegGPT(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        SegGPTOptions? options = null)
        : base(architecture, onnxModelPath, Validated(options ??= new SegGPTOptions()).NumClasses)
    {
        _options = new SegGPTOptions(options);
        _patchSize = _options.PatchSize;
        Options = _options;
        ApplyCanvasFallback(architecture);
        InitializeLayers();
    }

    private static SegGPTOptions Validated(SegGPTOptions options)
    {
        options.Validate();
        return options;
    }

    // The options are validated before the base sees the loss: the default loss reads the patch size.
    private static ILossFunction<T> ResolveLoss(ILossFunction<T>? lossFunction, SegGPTOptions options)
    {
        Validated(options);
        return lossFunction ?? new SegGPTInContextLoss<T>(options.PatchSize);
    }

    /// <summary>The paper's 896x448 canvas (prompt over query) when the architecture carries no input size.</summary>
    private void ApplyCanvasFallback(NeuralNetworkArchitecture<T> architecture)
    {
        if (architecture.InputHeight <= 0) _height = 896;
        if (architecture.InputWidth <= 0) _width = 448;
    }
    #endregion

    #region Public Methods
    /// <summary>
    /// Segments <paramref name="queryImage"/> from one in-context example: <paramref name="promptImage"/> and its mask.
    /// </summary>
    /// <param name="queryImage">The image to segment, <c>[3, h, w]</c> or <c>[1, 3, h, w]</c>.</param>
    /// <param name="promptImage">The example image, <c>[3, h', w']</c> or <c>[1, 3, h', w']</c>.</param>
    /// <param name="promptMask">The example's mask: <c>[3, h', w']</c> (RGB, the colours the prediction uses),
    /// <c>[1, h', w']</c> or <c>[h', w']</c> (repeated to three channels), optionally with a leading batch of one.</param>
    /// <returns>The query's predicted mask <c>[3, h, w]</c>, in the prompt mask's value space.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Show SegGPT one example of what you want (an image and its mask) and it paints the same kind
    /// of mask for your image. As the paper does, the prompt is stacked over the query into one canvas (each resized to
    /// half the canvas), the prompt mask over itself, and the bottom half of the predicted canvas is the query's mask,
    /// resized back to the query's size.
    /// </para>
    /// </remarks>
    public Tensor<T> SegmentInContext(Tensor<T> queryImage, Tensor<T> promptImage, Tensor<T> promptMask)
    {
        if (queryImage is null) throw new ArgumentNullException(nameof(queryImage));
        if (promptImage is null) throw new ArgumentNullException(nameof(promptImage));
        if (promptMask is null) throw new ArgumentNullException(nameof(promptMask));
        var (height, width) = CanvasSize();
        if (height % 2 != 0 || (_useNativeMode && height / 2 % Network.Configuration.PatchSize != 0))
            throw new InvalidOperationException($"The {height}x{width} canvas does not split into two halves of whole patches.");
        int half = height / 2;
        var query = AsImage(queryImage, nameof(queryImage), 3);
        int queryHeight = query.Shape[2], queryWidth = query.Shape[3];
        var images = Engine.TensorConcatenate(new[]
        {
            SpatialResampling.Resize(Engine, AsImage(promptImage, nameof(promptImage), 3), half, width),
            SpatialResampling.Resize(Engine, query, half, width),
        }, 2);
        var mask = SpatialResampling.Resize(Engine, AsImage(promptMask, nameof(promptMask), 3), half, width);
        var masks = Engine.TensorConcatenate(new[] { mask, mask }, 2);
        var canvas = Predict(Engine.TensorConcatenate(new[] { images, masks }, 1));                          // [1, 3, H, W]
        var bottom = Engine.TensorSlice(canvas, new[] { 0, 0, half, 0 }, new[] { 1, 3, height - half, width });
        return RemoveBatchDimension(SpatialResampling.Resize(Engine, bottom, queryHeight, queryWidth));
    }
    #endregion

    #region Private Methods
    // The ImageNet mean and deviation the official SegGPT processor normalizes images and masks with.
    private static readonly double[] ImageNetMean = { 0.485, 0.456, 0.406 };
    private static readonly double[] ImageNetStd = { 0.229, 0.224, 0.225 };

    private readonly int _patchSize;

    /// <summary>The canvas the network runs at: the architecture's size, the height rounded up to two halves of whole
    /// patches and the width to whole patches.</summary>
    private (int Height, int Width) CanvasSize()
    {
        int p = _patchSize;
        int height = (Math.Max(_height, 2 * p) + 2 * p - 1) / (2 * p) * (2 * p);
        int width = (Math.Max(_width, p) + p - 1) / p * p;
        return (height, width);
    }

    /// <summary>The network configuration the options select.</summary>
    internal SegGPTConfiguration BuildConfiguration()
    {
        var (height, width) = CanvasSize();
        return new SegGPTConfiguration
        {
            ImageHeight = height,
            ImageWidth = width,
            PatchSize = _options.PatchSize,
            Hidden = _options.HiddenSize,
            Depth = _options.NumLayers,
            Heads = _options.NumHeads,
            MlpDim = _options.MlpDim,
            PretrainImageSize = _options.PretrainImageSize,
            MergeIndex = _options.MergeIndex,
            IntermediateIndices = _options.IntermediateLayerIndices.ToArray(),
            DecoderHidden = _options.DecoderHiddenSize,
            DropPath = _options.DropRate,
        };
    }

    /// <summary>Loads a HuggingFace <c>SegGptForImageSegmentation</c> state dict.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    // [C, h, w], [1, C, h, w], or for masks [h, w], as [1, channels, h, w]; one channel is repeated.
    private Tensor<T> AsImage(Tensor<T> x, string name, int channels)
    {
        if (x.Rank == 2) x = Engine.Reshape(x, new[] { 1, 1, x.Shape[0], x.Shape[1] });
        else if (x.Rank == 3) x = AddBatchDimension(x);
        if (x.Rank != 4 || x.Shape[0] != 1)
            throw new ArgumentException($"Expected one image [C, h, w] or [1, C, h, w], got [{string.Join(", ", x.Shape.ToArray())}].", name);
        if (x.Shape[1] == 1 && channels != 1) x = Engine.TensorConcatenate(Enumerable.Repeat(x, channels).ToArray(), 1);
        if (x.Shape[1] != channels)
            throw new ArgumentException($"Expected {channels} channels (or one), got {x.Shape[1]}.", name);
        return x;
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? Forward(input) : PredictOnnx(input);

    /// <inheritdoc />
    /// <remarks>The predicted canvas <c>[B, 3, H, W]</c> (or <c>[3, H, W]</c>) of an image canvas <c>[B, 3, H, W]</c>
    /// (with an all-zero prompt mask) or of an image and a mask canvas stacked on channels, <c>[B, 6, H, W]</c>.</remarks>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        if (input.Rank != 4) throw new ArgumentException("SegGPT takes a canvas [C, H, W] or [B, C, H, W].", nameof(input));
        int batch = input.Shape[0], channels = input.Shape[1], height = input.Shape[2], width = input.Shape[3];
        var c = Network.Configuration;
        Tensor<T> images, masks;
        if (channels == 2 * c.Channels)
        {
            var half = new[] { batch, c.Channels, height, width };
            images = Engine.TensorSlice(input, new[] { 0, 0, 0, 0 }, half);
            masks = Engine.TensorSlice(input, new[] { 0, c.Channels, 0, 0 }, half);
        }
        else if (channels == c.Channels)
        {
            images = input;
            masks = new Tensor<T>(input.Shape.ToArray());
        }
        else
        {
            throw new ArgumentException(
                $"SegGPT takes an image canvas ({c.Channels} channels) or an image and a mask canvas ({2 * c.Channels} channels), got {channels}.", nameof(input));
        }

        bool resize = height != c.ImageHeight || width != c.ImageWidth;
        if (resize)
        {
            images = Engine.Interpolate(images, new[] { c.ImageHeight, c.ImageWidth }, InterpolateMode.Bilinear, false);
            int split = height / 2;
            if (channels == 2 * c.Channels && split > 0)
            {
                // Resize the visible half alone. A kernel straddling the seam would expose labels
                // from the query. The network replaces all query-mask patches with its mask token.
                var prompt = Engine.TensorSlice(masks, new[] { 0, 0, 0, 0 }, new[] { batch, c.Channels, split, width });
                var visible = Engine.Interpolate(prompt, new[] { c.ImageHeight / 2, c.ImageWidth }, InterpolateMode.Bilinear, false);
                var hidden = new Tensor<T>(new[] { batch, c.Channels, c.ImageHeight / 2, c.ImageWidth });
                masks = Engine.TensorConcatenate(new[] { visible, hidden }, 2);
            }
            else
            {
                // A single input row belongs entirely to the query and carries no visible prompt.
                masks = new Tensor<T>(new[] { batch, c.Channels, c.ImageHeight, c.ImageWidth });
            }
        }
        var output = Network.Forward(images, masks, IsTrainingMode, _trainingRandom);
        if (resize) output = Engine.Interpolate(output, new[] { height, width }, InterpolateMode.Bilinear, false);
        return hasBatch ? output : RemoveBatchDimension(output);
    }

    /// <summary>The native output has the canvas' resolution already; an ONNX export's output is resampled as before.</summary>
    private protected override bool ResamplesToInputResolution => !_useNativeMode;

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc/>
    /// <remarks>
    /// The target is the mask canvas (prompt mask over the query's mask): <c>[B, 3, H, W]</c>, or one channel
    /// (<c>[B, 1, H, W]</c>, <c>[B, H, W]</c>, <c>[H, W]</c>) repeated to three. An image canvas without a mask canvas takes
    /// the target as its mask stream, as the paper's in-context painting does: the stream's masked half (the part the
    /// loss scores) is replaced by the mask token, so only the visible prompt mask is read.
    /// </remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
    {
        var (preparedInput, preparedTarget) = base.PrepareTrainingPair(input, target, draw);
        if (preparedTarget is null || preparedInput.Rank != 4 || !_useNativeMode) return (preparedInput, preparedTarget);
        int batch = preparedInput.Shape[0], height = preparedInput.Shape[2], width = preparedInput.Shape[3];
        int channels = Network.Configuration.Channels;
        if (preparedTarget.Rank == 2) preparedTarget = Engine.Reshape(preparedTarget, new[] { 1, 1, preparedTarget.Shape[0], preparedTarget.Shape[1] });
        else if (preparedTarget.Rank == 3)
            preparedTarget = Engine.Reshape(preparedTarget, new[] { preparedTarget.Shape[0], 1, preparedTarget.Shape[1], preparedTarget.Shape[2] });
        if (preparedTarget.Rank == 4 && preparedTarget.Shape[1] == 1 && channels != 1)
            preparedTarget = Engine.TensorConcatenate(Enumerable.Repeat(preparedTarget, channels).ToArray(), 1);
        if (preparedTarget.Rank != 4 || !preparedTarget.Shape.ToArray().SequenceEqual(new[] { batch, channels, height, width }))
            throw new ArgumentException(
                $"SegGPT trains on a mask canvas [{batch}, {channels}, {height}, {width}] (or one channel); got [{string.Join(", ", preparedTarget.Shape.ToArray())}].",
                nameof(target));
        if (preparedInput.Shape[1] == channels)
            preparedInput = Engine.TensorConcatenate(new[] { preparedInput, preparedTarget }, 1);
        return (preparedInput, preparedTarget);
    }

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
        var onnxInput = CvTensorOps<T>.ToOnnxFloat(input);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "images";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) };
        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();
        var result = CvTensorOps<T>.FromOnnxFloat(outputTensor);
        if (!hasBatch) result = RemoveBatchDimension(result); return result;
    }
    #endregion

    #region Abstract Implementation
    /// <summary>
    /// Builds the paper's network.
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
            throw new NotSupportedException("SegGPT builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new SegGPTNetwork<T>(Engine, layers, BuildConfiguration());
        int seed = _options.Seed ?? 42;
        _network.Initialize(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
        _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.IndexOf(_network.DecoderEmbed);
    }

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
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "SegGPT" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "ModelSize", _options.ModelSize.ToString() }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };
    #endregion

    #region IPromptableSegmentation Implementation
    /// <summary>
    /// Keeps a copy of the image for the prompt methods: SegGPT's encoding depends on the prompt, so there is no
    /// prompt-free embedding to cache. The copy is the model's own, so a caller reusing its buffer for the next frame
    /// after <c>SetImage</c> does not change the image the prompts segment.
    /// </summary>
    protected override Tensor<T> EncodeImage(Tensor<T> image)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        return AsImage(image, nameof(image), 3).Clone();
    }

    /// <inheritdoc/>
    /// <remarks>The positive points (label &gt; 0) are drawn as discs of radius <c>max(1, max(h, w) / 32)</c> into a
    /// mask prompt, negative ones carved out of it, and the mask is segmented as <see cref="SegmentFromMask"/> does.</remarks>
    [AiDotNet.Attributes.ScalarKernel("Rasterizes host point prompts into a mask prompt; not differentiated.")]
    public override PromptedSegmentationResult<T> SegmentFromPoints(Tensor<T> points, Tensor<T> labels)
    {
        if (points is null) throw new ArgumentNullException(nameof(points));
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        if (points.Rank != 2 || points.Shape[1] != 2)
            throw new ArgumentException($"Points must have shape [N, 2]; got [{string.Join(", ", points.Shape.ToArray())}].", nameof(points));
        int count = points.Shape[0];
        if (labels.Rank != 1 || labels.Shape[0] != count)
            throw new ArgumentException($"Labels must have shape [{count}]; got [{string.Join(", ", labels.Shape.ToArray())}].", nameof(labels));
        var image = RequireImageEmbedding();
        int h = image.Shape[2], w = image.Shape[3];
        double[] xy = points.ToArray().Select(v => NumOps.ToDouble(v)).ToArray();
        double[] label = labels.ToArray().Select(v => NumOps.ToDouble(v)).ToArray();
        var mask = new double[h * w];
        int radius = Math.Max(1, Math.Max(h, w) / 32);
        foreach (bool positive in new[] { true, false })
            for (int i = 0; i < count; i++)
            {
                if (label[i] > 0 != positive) continue;
                double cx = xy[2 * i], cy = xy[2 * i + 1];
                for (int y = Math.Max(0, (int)Math.Floor(cy - radius)); y <= Math.Min(h - 1, (int)Math.Ceiling(cy + radius)); y++)
                    for (int x = Math.Max(0, (int)Math.Floor(cx - radius)); x <= Math.Min(w - 1, (int)Math.Ceiling(cx + radius)); x++)
                        if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= radius * radius) mask[y * w + x] = positive ? 1.0 : 0.0;
            }
        return SegmentFromMask(new Tensor<double>(mask, new[] { h, w }).Cast<T>());
    }

    /// <inheritdoc/>
    /// <remarks>The box <c>(x1, y1, x2, y2)</c> is filled into a mask prompt and segmented as <see cref="SegmentFromMask"/>
    /// does.</remarks>
    public override PromptedSegmentationResult<T> SegmentFromBox(Tensor<T> box)
    {
        if (box is null) throw new ArgumentNullException(nameof(box));
        if (box.Rank != 1 || box.Shape[0] != 4)
            throw new ArgumentException($"A box must have shape [4] (x1, y1, x2, y2); got [{string.Join(", ", box.Shape.ToArray())}].", nameof(box));
        var image = RequireImageEmbedding();
        int h = image.Shape[2], w = image.Shape[3];
        int x1 = (int)NumOps.ToDouble(box[0]), y1 = (int)NumOps.ToDouble(box[1]);
        int x2 = (int)NumOps.ToDouble(box[2]), y2 = (int)NumOps.ToDouble(box[3]);
        return SegmentFromMask(Common.SegmentationTensorOps.BoxMask<T>(h, w, x1, y1, x2, y2));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// SegGPT's in-context prompt with the set image as its own example: the prompt pair is the image and the binary mask
    /// (positive values are 1, the rest 0, repeated to three channels, ImageNet-normalized into the network's input space
    /// like the image; resized to the image), and the image is the query. The prediction is mapped back out of that space
    /// (times the deviation, plus the mean, per channel) before it is read. The result holds one mask, the channel mean of
    /// the de-normalized prediction thresholded at 0.5 (<c>LowResLogits</c> is that
    /// mean <c>[1, h, w]</c>); its score is the mean value over the mask (0 when empty) and its stability the ratio of the
    /// areas at 0.55 and 0.45. For a separate example image use <see cref="SegmentInContext"/>.
    /// </remarks>
    [AiDotNet.Attributes.ScalarKernel("Host post-processing of the detached prediction into a mask and score.")]
    public override PromptedSegmentationResult<T> SegmentFromMask(Tensor<T> mask)
    {
        if (mask is null) throw new ArgumentNullException(nameof(mask));
        if (mask.Rank != 2) throw new ArgumentException($"Mask must have shape [H, W]; got rank {mask.Rank}.", nameof(mask));
        var image = RequireImageEmbedding();
        int h = image.Shape[2], w = image.Shape[3];
        var binary = Engine.TensorGreaterThan(mask, NumOps.Zero);
        var single = Engine.Reshape(binary, new[] { 1, 1, mask.Shape[0], mask.Shape[1] });
        if (mask.Shape[0] != h || mask.Shape[1] != w) single = SpatialResampling.Resize(Engine, single, h, w);
        // Into the network's input space: each of the three channels normalized with its ImageNet mean and deviation.
        var channelsIn = new Tensor<T>[3];
        for (int ch = 0; ch < 3; ch++)
            channelsIn[ch] = Engine.TensorMultiplyScalar(Engine.TensorAddScalar(single, NumOps.FromDouble(-ImageNetMean[ch])),
                NumOps.FromDouble(1.0 / ImageNetStd[ch]));
        var prompt = Engine.TensorConcatenate(channelsIn, 1);
        var predicted = SegmentInContext(image, image, prompt);                                                 // [3, h, w]
        double[] values = predicted.ToArray().Select(v => NumOps.ToDouble(v)).ToArray();
        int hw = h * w, channels = predicted.Shape[0];
        var score = new double[hw];
        var maskValues = new double[hw];
        double sum = 0, area = 0, areaLow = 0, areaHigh = 0;
        for (int i = 0; i < hw; i++)
        {
            double v = 0;
            // Out of the input space: times the channel's deviation plus its mean.
            for (int ch = 0; ch < channels; ch++) v += values[ch * hw + i] * ImageNetStd[ch % 3] + ImageNetMean[ch % 3];
            v /= channels;
            score[i] = v;
            if (v >= 0.5) { maskValues[i] = 1.0; area++; sum += v; }
            if (v >= 0.45) areaLow++;
            if (v >= 0.55) areaHigh++;
        }
        return new PromptedSegmentationResult<T>
        {
            Masks = new Tensor<double>(maskValues, new[] { 1, h, w }).Cast<T>(),
            Scores = new[] { area > 0 ? sum / area : 0.0 },
            LowResLogits = new Tensor<double>(score, new[] { 1, h, w }).Cast<T>(),
            StabilityScores = new[] { areaLow > 0 ? areaHigh / areaLow : 0.0 },
        };
    }

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">Always: SegGPT segments what an in-context example shows and has no
    /// prompt-free mode.</exception>
    public override List<PromptedSegmentationResult<T>> SegmentEverything()
        => throw new NotSupportedException("SegGPT segments from an in-context example (SegmentInContext, SegmentFromMask) and has no automatic mode.");
    #endregion
}

/// <summary>
/// SegGPT's training loss (<c>SegGptLoss</c>; Wang et al. 2023, in-context coloring): the smooth-L1 loss with β = 0.01
/// between the predicted canvas and the mask canvas, averaged over the pixels of the masked patches only (the second half
/// of the patch grid in raster order, the patches the network paints).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// The prediction and the target are <c>[B, C, H, W]</c> (or one unbatched <c>[C, H, W]</c>) canvases. On resized
/// canvases the query starts at row <c>H / 2</c> (integer division), matching the prompt split in the forward pass.
/// Per element the loss is <c>0.5·d²/β</c> where <c>|d| &lt; β</c> and <c>|d| − 0.5·β</c>
/// elsewhere (<c>F.smooth_l1_loss</c>); the sum over the masked pixels of every channel and sample is divided by their
/// count, as <c>(loss * mask).sum() / mask.sum()</c>.
/// </remarks>
internal sealed class SegGPTInContextLoss<T> : LossFunctionBase<T>, AiDotNet.Interfaces.ITensorSampleLoss<T>
{
    private readonly int _patchSize;
    private readonly double _beta;

    /// <summary>Creates the loss for canvases cut into <paramref name="patchSize"/>-pixel patches.</summary>
    internal SegGPTInContextLoss(int patchSize, double beta = 0.01)
    {
        if (patchSize <= 0) throw new ArgumentOutOfRangeException(nameof(patchSize), "The patch side must be positive.");
        if (beta <= 0) throw new ArgumentOutOfRangeException(nameof(beta), "β must be positive.");
        _patchSize = patchSize;
        _beta = beta;
    }

    /// <inheritdoc />
    T AiDotNet.Interfaces.ITensorSampleLoss<T>.Score(Tensor<T> predicted, Tensor<T> target)
    {
        using var scope = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return ComputeTapeLoss(predicted, target).ToArray()[0];
    }

    /// <remarks>Vectors carry no canvas geometry, so this is the smooth-L1 mean over every element.</remarks>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        var shape = new[] { predicted.Length };
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var loss = SmoothL1(new Tensor<T>(shape, predicted), new Tensor<T>(shape, actual));
        return Engine.ReduceMean(loss, new[] { 0 }, keepDims: false).ToArray()[0];
    }

    /// <summary>The constant weights <c>[1, 1, H, W]</c>: 1 on the masked patches' pixels, with their count.</summary>
    [AiDotNet.Attributes.ScalarKernel("Builds the constant masked-pixel weights from the patch layout.")]
    private static (Tensor<T> Weights, int Count) MaskedPixelWeights(int h, int w, int patchSize)
    {
        int gh = h / patchSize, gw = w / patchSize, count = 0;
        // Native canvases contain two halves of whole patches. After resampling, Forward still
        // treats exactly the first h / 2 rows as the prompt, including zero rows for a one-row image.
        bool wholeHalves = gh % 2 == 0 && h % patchSize == 0 && w % patchSize == 0;
        var weights = new Tensor<T>(new[] { 1, 1, h, w });
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                if (wholeHalves ? SegGPTNetwork<T>.IsMaskedPixel(y, x, patchSize, gh, gw) : y >= h / 2)
                {
                    weights[y * w + x] = MathHelper.GetNumericOperations<T>().One;
                    count++;
                }
        return (weights, count);
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (predicted.Rank == 3)
            predicted = Engine.Reshape(predicted, new[] { 1 }.Concat(predicted.Shape.ToArray()).ToArray());
        if (target.Rank == 3)
            target = Engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray());
        if (predicted.Rank != 4)
            throw new ArgumentException($"Expected a canvas [B, C, H, W] or [C, H, W], got rank {predicted.Rank}.", nameof(predicted));
        if (!target.Shape.ToArray().SequenceEqual(predicted.Shape.ToArray()))
            throw new ArgumentException(
                $"The target [{string.Join(", ", target.Shape.ToArray())}] does not match the prediction [{string.Join(", ", predicted.Shape.ToArray())}].",
                nameof(target));
        int c = predicted.Shape[1], h = predicted.Shape[2], w = predicted.Shape[3];
        if (predicted.Shape[0] <= 0 || c <= 0 || h <= 0 || w <= 0)
            throw new ArgumentException("Every canvas dimension must be positive.", nameof(predicted));

        var (weights, count) = MaskedPixelWeights(h, w, _patchSize);
        var loss = Engine.TensorMultiply(SmoothL1(predicted, target), Engine.TensorBroadcastTo(weights, predicted.Shape.ToArray()));
        var sum = Engine.ReduceSum(loss, new[] { 0, 1, 2, 3 }, keepDims: false);
        // SegGptLoss divides by mask.sum() (modeling_seggpt.py L721-L727): with one mask per image, the mean over every
        // image's masked pixels, so the loss and its gradients do not grow with the batch.
        return Engine.TensorMultiplyScalar(sum, NumOps.FromDouble(1.0 / ((double)count * predicted.Shape[0] * c)));
    }

    private Tensor<T> SmoothL1(Tensor<T> predicted, Tensor<T> target)
    {
        var diff = Engine.TensorSubtract(predicted, target);
        var absolute = Engine.TensorAbs(diff);
        var quadratic = Engine.TensorMultiplyScalar(Engine.TensorMultiply(diff, diff), NumOps.FromDouble(0.5 / _beta));
        var linear = Engine.TensorSubtractScalar(absolute, NumOps.FromDouble(0.5 * _beta));
        return Engine.TensorWhere(Engine.TensorLessThan(absolute, NumOps.FromDouble(_beta)), quadratic, linear);
    }
}
