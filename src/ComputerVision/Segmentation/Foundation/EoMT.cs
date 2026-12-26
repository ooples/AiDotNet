using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// EoMT: Encoder-only Mask Transformer for universal image segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> EoMT dramatically simplifies segmentation by removing the complex pixel
/// decoder and transformer decoder used by models like Mask2Former. Instead, mask queries are
/// inserted directly into a plain Vision Transformer (DINOv2), making EoMT 4.4x faster while
/// maintaining competitive accuracy. Think of it as the "minimalist" approach to segmentation.
/// </para>
/// <para>
/// <b>Technical Details:</b> the official network (tue-mps/eomt <c>models/eomt.py</c>, <c>models/vit.py</c>,
/// <c>models/scale_block.py</c>; defaults from <c>configs/dinov2/coco/panoptic/eomt_large_640.yaml</c>), see
/// <see cref="EoMTNetwork{T}"/>:
/// - A plain DINOv2 ViT (ViT-L/16 with 4 registers by default) whose last L2 blocks (4 for ViT-L, 3 for ViT-S/B) also
///   process 200 learned queries prepended to the tokens
/// - Masked attention in those blocks during training, each query's mask dropped with a probability annealed to 1
///   (the official polynomial schedule), so inference runs unmasked
/// - Mask module: a linear class head (K + 1) and a 3-layer mask MLP dotted with the patch tokens upscaled to stride 4 by
///   two ScaleBlocks (2×2 transposed convolution, GELU, 3×3 depthwise convolution, LayerNorm)
/// - Forward returns MaskFormer's semantic inference at the input resolution (log of the class-probability-weighted mask
///   probabilities); SegmentPanoptic merges the query masks (mask and overlap thresholds 0.8)
/// - Train minimizes Mask2Former's set-prediction loss (Hungarian matching on 2·class + 5·BCE + 5·Dice, no-object weight
///   0.1) on the final prediction and on the prediction before each query block (deep supervision); input pixels are 0..1
/// </para>
/// <para>
/// <b>Reference:</b> Kerssies et al., "Your ViT is Secretly an Image Segmentation Model", CVPR 2025.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.ImageSegmentation,
///     inputHeight: 640, inputWidth: 640, inputDepth: 3, outputSize: 133);
/// var model = new EoMT&lt;double&gt;(architecture);
/// var panoptic = model.SegmentPanoptic(image);             // [3, 640, 640], pixel values 0..1
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Your ViT is Secretly an Image Segmentation Model", "https://arxiv.org/abs/2503.19108", Year = 2025, Authors = "Tommie Kerssies, Niccolò Cavagnero, Alexander Hermans, Narges Norouzi, Giuseppe Averta, Bastian Leibe, Gijs Dubbelman, Daan de Geus")]
public partial class EoMT<T> : Common.PanopticSegmentationBase<T>
{
    /// <inheritdoc />
    /// <remarks>The semantic scores are brought back to the input's size, as the official inference does.</remarks>
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => SpatialStrideContract(inputRank, 1);

    private readonly EoMTOptions _options;
    private readonly int _numQueries;

    /// <summary>
    /// The caller's loss argument, kept as given: null selects the set-prediction loss. The base holds the resolved
    /// per-pixel loss, which is never null, so a clone replays the constructor with this field instead.
    /// </summary>
    private ILossFunction<T>? _lossFunction;
    private EoMTNetwork<T>? _network;

    /// <summary>The training steps taken, which drive the attention-mask annealing.</summary>
    private long _trainingStep;

    /// <summary>Draws which queries' attention masks are dropped during training.</summary>
    private Random _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);

    internal bool UseNativeMode => _useNativeMode;

    /// <summary>Whether training minimizes the set-prediction loss (no loss function was given).</summary>
    internal bool UsesSetPredictionLoss => _lossFunction is null;
    internal EoMTModelSize ModelSize => _options.ModelSize;

    /// <summary>The network (ViT, queries and mask module).</summary>
    internal EoMTNetwork<T> Network => _network ?? throw new InvalidOperationException("The native network is not initialized.");

    /// <summary>
    /// The stuff/thing split of the panoptic base: the first third of the class list is "stuff" (amorphous regions
    /// like sky or road), the rest are countable "things".
    /// </summary>
    private static int StuffClassCount(int numClasses) => Math.Max(1, numClasses / 3);

    /// <summary>Initializes EoMT in native (trainable) mode.</summary>
    /// <param name="architecture">Neural network architecture defining input dimensions (640×640 when unset).</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW at the paper's 1e-4, weight decay 0.05).</param>
    /// <param name="lossFunction">A per-pixel loss on the semantic scores; when null (the default) EoMT trains with
    /// Mask2Former's set-prediction loss, as the paper does.</param>
    /// <param name="options">Model hyperparameters. Defaults to EoMT's published values.</param>
    public EoMT(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        EoMTOptions? options = null)
        : this(options ?? new EoMTOptions(), architecture, optimizer, lossFunction)
    {
    }

    /// <summary>
    /// Initializes EoMT from an already-resolved options instance (the base constructor needs NumClasses before the
    /// body runs).
    /// </summary>
    private EoMT(
        EoMTOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction)
        : base(architecture, optimizer, Common.IgnoreIndexCrossEntropyLoss<T>.Resolve(lossFunction, options.IgnoreIndex, options.NumClasses), options.NumClasses,
               StuffClassCount(options.NumClasses), options.NumClasses - StuffClassCount(options.NumClasses))
    {
        options.Validate();
        _options = options;
        Options = _options;
        _numQueries = options.NumQueries;
        _lossFunction = lossFunction;
        ApplyDefaultGeometry(architecture);
        InitializeLayers();
    }

    /// <summary>Initializes EoMT in ONNX (inference-only) mode.</summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Model hyperparameters. Defaults to EoMT's published values.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public EoMT(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        EoMTOptions? options = null)
        : this(options ?? new EoMTOptions(), architecture, onnxModelPath)
    {
    }

    /// <summary>Initializes ONNX-mode EoMT from an already-resolved options instance.</summary>
    private EoMT(
        EoMTOptions options,
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath)
        : base(architecture, onnxModelPath, options.NumClasses,
               StuffClassCount(options.NumClasses), options.NumClasses - StuffClassCount(options.NumClasses))
    {
        options.Validate();
        _options = options;
        Options = _options;
        _numQueries = options.NumQueries;
        ApplyDefaultGeometry(architecture);
        InitializeLayers();
    }

    /// <summary>The paper's 640×640 when the architecture leaves the input size unset.</summary>
    private void ApplyDefaultGeometry(NeuralNetworkArchitecture<T> architecture)
    {
        if (architecture.InputHeight <= 0) _height = 640;
        if (architecture.InputWidth <= 0) _width = 640;
    }

    /// <summary>tue-mps/eomt aa017c3, main.py: gradient_clip_val 0.01, by norm.</summary>
    private protected override double PaperGradientClipNorm => 0.01;

    /// <summary>EoMT's AdamW learning rate (1e-4, <c>MaskClassificationPanoptic</c>'s default).</summary>
    protected override double DefaultLearningRate => 1e-4;

    /// <summary>EoMT's AdamW weight decay (0.05).</summary>
    protected override double DefaultWeightDecay => 0.05;

    /// <summary>The network's configuration: the selected size with any overrides, at the architecture's size.</summary>
    internal static EoMTConfiguration Configuration(EoMTOptions options, int height, int width, int channels)
    {
        var preset = EoMTConfiguration.For(options.ModelSize);
        if (options.ArchitectureScale is { } scale) preset = preset.Scaled(scale);
        return preset with
        {
            ImageHeight = height,
            ImageWidth = width,
            Channels = channels,
            EmbedDim = options.EmbedDim ?? preset.EmbedDim,
            Depth = options.Depth ?? preset.Depth,
            Heads = options.Heads ?? preset.Heads,
            QueryBlocks = options.QueryBlocks ?? preset.QueryBlocks,
            Queries = options.NumQueries,
            Classes = options.NumClasses,
        };
    }

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("EoMT builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new EoMTNetwork<T>(Engine, layers, Configuration(_options, _height, _width, _channels));
        int seed = _options.Seed ?? 42;
        _network.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
        _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.Count;
    }

    /// <summary>Loads an official EoMT state dict (the <c>network.</c> module's names; see
    /// <see cref="EoMTNetwork{T}.LoadTorchWeights"/>).</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    // ------------------------------------------------------------------ inference

    /// <summary>MaskFormer's semantic inference <c>[B, K, H, W]</c> (log scores) of the final prediction.</summary>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var predictions = Network.Forward(input);
        var scores = SemanticScores(predictions[predictions.Count - 1], input.Shape[2], input.Shape[3]);
        return hasBatch ? scores : RemoveBatchDimension(scores);
    }

    /// <summary>The mask logits bilinearly resized to <paramref name="height"/>×<paramref name="width"/>, as
    /// <c>[B, Q, H·W]</c>.</summary>
    private Tensor<T> FullResolutionMasks(EoMTPrediction<T> prediction, int height, int width)
    {
        var masks = prediction.MaskLogits;
        if (masks.Shape[2] != height || masks.Shape[3] != width) masks = SpatialResampling.Resize(Engine, masks, height, width);
        return Engine.Reshape(masks, new[] { masks.Shape[0], _numQueries, height * width });
    }

    private Tensor<T> SemanticScores(EoMTPrediction<T> prediction, int height, int width)
    {
        var masks = FullResolutionMasks(prediction, height, width);
        int b = masks.Shape[0];
        var probabilities = Engine.Softmax(prediction.ClassLogits, axis: 2);
        var withoutVoid = Engine.TensorSlice(probabilities, new[] { 0, 0, 0 }, new[] { b, _numQueries, _numClasses });
        return Common.MaskClassificationOps.SemanticLogScores(withoutVoid, Engine.TensorSigmoid(masks), height, width);
    }

    /// <inheritdoc />
    /// <remarks>The official panoptic inference: each query's class (no-object excluded) and mask probabilities are merged
    /// by Mask2Former's rule with EoMT's mask and overlap thresholds (0.8 each). Native mode only.</remarks>
    public override PanopticSegmentationResult<T> SegmentPanoptic(Tensor<T> image)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (!_useNativeMode) return SegmentPanopticFromSemanticPrediction(image);
        var batched = image.Rank == 4 ? image : AddBatchDimension(image);
        if (batched.Shape[0] != 1) throw new ArgumentException("SegmentPanoptic takes a single image.", nameof(image));
        using var noGrad = new NoGradScope<T>();
        var predictions = Network.Forward(batched);
        var final = predictions[predictions.Count - 1];
        int h = batched.Shape[2], w = batched.Shape[3];
        var masks = Engine.Reshape(Engine.TensorSigmoid(FullResolutionMasks(final, h, w)), new[] { _numQueries, h, w });
        var probabilities = Engine.Reshape(Engine.Softmax(final.ClassLogits, axis: 2), new[] { _numQueries, _numClasses + 1 });
        var isThing = new bool[_numClasses];
        for (int c = _numStuffClasses; c < _numClasses; c++) isThing[c] = true;
        return Common.MaskClassificationOps.MergeMask2Former(probabilities, masks, isThing, _options.ObjectMaskThreshold, _options.OverlapThreshold);
    }

    // ------------------------------------------------------------------ training

    /// <inheritdoc />
    /// <remarks>A loss configured after construction replaces the set-prediction objective, as the constructor's does.</remarks>
    private protected override void OnLossFunctionConfigured(ILossFunction<T> lossFunction) => _lossFunction = lossFunction;

    /// <summary>
    /// Trains with Mask2Former's set-prediction loss (EoMT's <c>MaskClassificationLoss</c>) when no loss function was
    /// given, then advances the attention-mask annealing by one step (the official <c>on_train_batch_end</c>).
    /// </summary>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
    {
        if (!UsesSetPredictionLoss) return false;
        if (!_useNativeMode) throw new NotSupportedException("Training is not supported in ONNX inference mode.");
        TrainWithCustomObjective(input, expected, SetPredictionLoss);
        _trainingStep++;
        return true;
    }

    /// <summary>
    /// The set-prediction loss of one training batch: the training forward (masked attention at the current annealing
    /// probabilities), and the loss of every prediction (one before each query block, and the final one) summed. The
    /// target is the semantic segmentation <c>[B, K, H, W]</c> or a <c>[B, H, W]</c> class-index map; every class present
    /// in an image is one ground-truth segment, and pixels of the ignored label belong to no segment.
    /// </summary>
    internal Tensor<T> SetPredictionLoss(Tensor<T> input, Tensor<T> expected)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (expected is null) throw new ArgumentNullException(nameof(expected));
        bool hasBatch = input.Rank == 4;
        var batched = hasBatch ? input : AddBatchDimension(input);
        var target = hasBatch ? expected : Engine.Reshape(expected, new[] { 1 }.Concat(expected.Shape.ToArray()).ToArray());
        int b = batched.Shape[0], h = batched.Shape[2], w = batched.Shape[3];
        var segments = Segments(target, b, h, w);
        Tensor<T>? total = null;
        foreach (var prediction in Network.Forward(batched, MaskProbabilities(), _trainingRandom))
        {
            var term = Common.MaskSetPredictionLoss.Mask2Former(prediction.ClassLogits, FullResolutionMasks(prediction, h, w), segments,
                Common.MaskPointSamplingSettings.Mask2Former, h, w, _trainingRandom.NextDouble);
            total = total is null ? term : Engine.TensorAdd(total, term);
        }
        return total ?? throw new InvalidOperationException("EoMT produced no prediction.");
    }

    /// <summary>The ground-truth segments, leaving out the pixels of <see cref="EoMTOptions.IgnoreIndex"/>.</summary>
    private Common.MaskSetPredictionLoss.Segments<T>[] Segments(Tensor<T> target, int batch, int height, int width)
    {
        if (_options.IgnoreIndex is not int ignored || target.Rank != 3)
            return Common.MaskSetPredictionLoss.SemanticSegments(target, _numClasses, batch, height, width);
        if (target.Shape[0] != batch || target.Shape[1] != height || target.Shape[2] != width)
            throw new ArgumentException($"The target must be a [{batch}, {height}, {width}] class-index map.", nameof(target));
        int hw = height * width;
        var labels = target.Cast<double>().Contiguous().ToArray();
        var result = new Common.MaskSetPredictionLoss.Segments<T>[batch];
        for (int b = 0; b < batch; b++)
        {
            var present = new SortedSet<int>();
            for (int p = 0; p < hw; p++)
            {
                int label = (int)Math.Round(labels[b * hw + p]);
                if (label == ignored) continue;
                if (label < 0 || label >= _numClasses)
                    throw new ArgumentException($"Target class indices must lie in [0, {_numClasses}) or be the ignored {ignored}.", nameof(target));
                present.Add(label);
            }
            var classes = present.ToArray();
            var masks = new double[classes.Length * hw];
            for (int m = 0; m < classes.Length; m++)
                for (int p = 0; p < hw; p++)
                    if ((int)Math.Round(labels[b * hw + p]) == classes[m]) masks[m * hw + p] = 1.0;
            result[b] = new Common.MaskSetPredictionLoss.Segments<T>(new Tensor<double>(masks, new[] { classes.Length, hw }).Cast<T>(), classes);
        }
        return result;
    }

    /// <summary>
    /// The attention-mask probability of each query block at the current step (the official <c>mask_annealing</c>):
    /// 1 before its start step, 0 from its end step, and <c>(1 - progress)^0.9</c> between.
    /// </summary>
    internal double[] MaskProbabilities()
    {
        var c = Network.Configuration;
        var (start, end) = AnnealingSchedule(c.QueryBlocks);
        var p = new double[c.QueryBlocks];
        for (int i = 0; i < p.Length; i++)
        {
            if (_trainingStep < start[i]) p[i] = 1.0;
            else if (_trainingStep >= end[i]) p[i] = 0.0;
            else p[i] = Math.Pow(1.0 - (double)(_trainingStep - start[i]) / (end[i] - start[i]), _options.AnnealingPower);
        }
        return p;
    }

    /// <summary>The annealing's start and end steps per query block: the options' or the official COCO panoptic 640
    /// schedule for this many query blocks.</summary>
    private (int[] Start, int[] End) AnnealingSchedule(int blocks)
    {
        if (_options.AttentionMaskAnnealingStartSteps is { } s && _options.AttentionMaskAnnealingEndSteps is { } e)
        {
            if (s.Length != blocks) throw new InvalidOperationException($"The annealing schedule needs one step pair per query block ({blocks}).");
            return (s, e);
        }
        if (blocks == 4) return (new[] { 14782, 29564, 44346, 59128 }, new[] { 29564, 44346, 59128, 73910 });
        if (blocks == 3) return (new[] { 14782, 36955, 59128 }, new[] { 29564, 51737, 73910 });
        // Another block count spreads the official span (steps 14782 to 73910) evenly over the blocks.
        var start = new int[blocks];
        var end = new int[blocks];
        double span = (73910.0 - 14782.0) / (blocks + 1);
        for (int i = 0; i < blocks; i++)
        {
            start[i] = (int)Math.Round(14782 + i * span);
            end[i] = (int)Math.Round(14782 + (i + 2) * span);
        }
        return (start, end);
    }

    /// <summary>The training forward draws which queries' masks are dropped on the host each step, which a compiled plan
    /// would replay as constants, so this model trains on the eager tape.</summary>
    protected override bool SupportsFusedCompiledTraining => false;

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
        if (_onnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);

        var onnxInput = CvTensorOps<T>.ToOnnxFloat(input);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "pixel_values";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) };

        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();
        var result = CvTensorOps<T>.FromOnnxFloat(outputTensor);
        if (!hasBatch) result = RemoveBatchDimension(result);
        return result;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "EoMT" }, { "InputHeight", _height }, { "InputWidth", _width },
                { "InputChannels", _channels }, { "NumClasses", _numClasses },
                { "NumQueries", _numQueries }, { "ModelSize", _options.ModelSize.ToString() },
                { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
