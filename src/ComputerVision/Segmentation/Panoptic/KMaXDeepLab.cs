using System.IO;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.Panoptic;

/// <summary>
/// kMaX-DeepLab: k-means Mask Transformer for panoptic segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Panoptic segmentation (stuff + things). Scene understanding for autonomous driving.
///
/// Common use cases:
/// - Panoptic segmentation (stuff + things)
/// - Scene understanding for autonomous driving
/// - Robotics environment parsing
/// - Dense scene labeling
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - k-means cross-attention replacing standard cross-attention: every pixel is assigned to its argmax cluster and
///   the assigned pixel values update the cluster centers
/// - Each decoder stage: k-means cross-attention, self-attention among the centers and an FFN, each with learnable
///   projections, residual connections and BatchNorm (deeplab2's kMaXTransformerLayer)
/// - Trained with the PQ-style loss, the mask-ID cross-entropy, the pixel-wise instance discrimination loss and an
///   auxiliary semantic loss, every decoder stage supervised (weights in <see cref="KMaXDeepLabOptions"/>)
/// </para>
/// <para>
/// <b>Reference:</b> Yu et al., "k-means Mask Transformer", ECCV 2022.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a kMaX-DeepLab model for panoptic segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 133);
/// var model = new KMaXDeepLab&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new KMaXDeepLab&lt;double&gt;(architecture,
///     options: new KMaXDeepLabOptions { NumClasses = 133, DropRate = 0.1, ModelSize = KMaXDeepLabModelSize.R50 });
///
/// // Or load a pre-trained ONNX model for autonomous driving scene parsing
/// var onnxModel = new KMaXDeepLab&lt;double&gt;(architecture, "kmaxdeeplab.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("k-means Mask Transformer", "https://arxiv.org/abs/2207.04044", Year = 2022, Authors = "Yu et al.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 5e-4, WeightDecay = 0.05,
                WarmupSteps = 5000, Schedule = LearningRateSchedulerType.LinearWarmup, ReferenceBatchSize = 64,
                Source = "Yu et al. 2022, Sec. 4 (Training and testing; COCO dataset): AdamW with weight decay "
                        + "0.05, batch size 64, and a learning rate that rises linearly from 0 to 5e-4 over the "
                        + "first 5k steps. The segmentation default (AdamW at 1e-3, decay 0.01) raised the "
                        + "loss from 1.98 to 2.63 in two steps on the nightly heavy lane (#2087).")]
public partial class KMaXDeepLab<T> : Common.PanopticSegmentationBase<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// The stride-4 cluster masks are bilinearly upsampled to the input, so the output keeps the input's spatial size.
    /// </remarks>
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => SpatialStrideContract(inputRank, 1);

    private readonly KMaXDeepLabOptions _options;

    #region Fields
    // Only KMaXDeepLab's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from PanopticSegmentationBase -> SegmentationModelBase.
    private readonly KMaXDeepLabModelSize _modelSize;
    private readonly int[] _channelDims;
    // The backbone (deeplab2's R50 or ConvNeXt-L) and the pixel decoder's stage depths and widths.
    private readonly Common.MultiScaleBackboneConfiguration _backboneConfiguration;
    private readonly KMaXPixelDecoderShape _pixelDecoderShape;
    private Common.IMultiScaleBackbone<T>? _backbone;
    private KMaXPixelDecoder<T>? _pixelDecoder;
    private int _pixelDecoderEnd;
    // Mask-classification head (Yu et al. 2022): N cluster centers compared with a D-wide pixel embedding,
    // refined by NumKMeansIterations k-means cross-attention updates.
    private readonly int _numClusters;
    private readonly int _pixelDim;
    private readonly int _kMeansIterations;
    private readonly Common.KMaXDecoderShape _decoderShape;
    private readonly Common.SemanticDecoderShape _semanticShape;
    private readonly Common.KMaXLossSettings _lossSettings;
    // Draws the auxiliary losses' pixel samples (Gumbel top-k); seeded from Options.Seed, else from the seed the model reports.
    private readonly Random _lossRandom;
    // Retained verbatim (including null) so ClonePlanGenerator passes null on default-objective clones rather than
    // NeuralNetworkBase.LossFunction's non-null fallback, keeping _usesSetPredictionLoss true across clones.
    private ILossFunction<T>? _lossFunction;
    // True when no loss function was supplied: training then uses the paper's set-prediction loss.
    private bool _usesSetPredictionLoss => _lossFunction is null;
    #endregion

    #region Properties
    // SupportsTraining, NumClasses, InputHeight, InputWidth, IsOnnxMode, NumStuffClasses and
    // NumThingClasses are all inherited and say exactly the same thing.
    internal bool UseNativeMode => _useNativeMode;
    internal KMaXDeepLabModelSize ModelSize => _modelSize;
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes KMaXDeepLab in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function. When null, training uses kMaX-DeepLab's loss (Hungarian matching,
    /// PQ-style loss, mask-ID cross-entropy, pixel-wise instance discrimination and the auxiliary semantic loss, with
    /// the weights of <see cref="KMaXDeepLabOptions"/>); a supplied loss is applied to the semantic scores.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable KMaXDeepLab model.
    /// </para>
    /// </remarks>
    public KMaXDeepLab(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        KMaXDeepLabOptions? options = null)
        // The base resolves height/width/channels/numClasses/native-mode from the architecture and
        // defaults `optimizer` lazily via CreateDefaultOptimizer(), so null is passed straight through.
        // The stuff/thing split is the same one/two-thirds rule the explicit interface members used.
        : base(architecture, optimizer, lossFunction, (options ??= new KMaXDeepLabOptions()).NumClasses,
            Math.Max(1, options.NumClasses / 3), options.NumClasses - Math.Max(1, options.NumClasses / 3))
    {
        _options = options; Options = _options;
        _options.Validate();
        if (double.IsNaN(_options.MaxGradNorm) || double.IsInfinity(_options.MaxGradNorm))
            throw new ArgumentException("MaxGradNorm must be finite.", nameof(options));
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
        // KMaXDeepLab's own fallback input geometry is 640x640, not the base's 512.
        if (architecture.InputHeight <= 0) _height = 640;
        if (architecture.InputWidth <= 0) _width = 640;
        _modelSize = _options.ModelSize;
        (_numClusters, _pixelDim, _kMeansIterations) = ValidateHead(_options);
        (_decoderShape, _semanticShape, _lossSettings, _lossRandom) = DecoderSettings(_options, _pixelDim, _options.Seed ?? UsedSeed);
        (_backboneConfiguration, _channelDims, _pixelDecoderShape) = ArchitectureSettings(_options, _channels);
        _lossFunction = lossFunction;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes KMaXDeepLab in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained KMaXDeepLab from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public KMaXDeepLab(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        KMaXDeepLabOptions? options = null)
        // The base validates the path, sets ONNX mode, resolves the input geometry and opens the
        // InferenceSession.
        : base(architecture, onnxModelPath, (options ??= new KMaXDeepLabOptions()).NumClasses,
            Math.Max(1, options.NumClasses / 3), options.NumClasses - Math.Max(1, options.NumClasses / 3))
    {
        _options = options; Options = _options;
        _options.Validate();
        if (double.IsNaN(_options.MaxGradNorm) || double.IsInfinity(_options.MaxGradNorm))
            throw new ArgumentException("MaxGradNorm must be finite.", nameof(options));
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
        // KMaXDeepLab's own fallback input geometry is 640x640, not the base's 512.
        if (architecture.InputHeight <= 0) _height = 640;
        if (architecture.InputWidth <= 0) _width = 640;
        _modelSize = _options.ModelSize;
        (_numClusters, _pixelDim, _kMeansIterations) = ValidateHead(_options);
        (_decoderShape, _semanticShape, _lossSettings, _lossRandom) = DecoderSettings(_options, _pixelDim, _options.Seed ?? UsedSeed);
        (_backboneConfiguration, _channelDims, _pixelDecoderShape) = ArchitectureSettings(_options, _channels);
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
    /// <para>
    /// The output is MaskFormer's semantic inference over the mask-classification head,
    /// <c>log(sum_n p(class | cluster n) * p(pixel in cluster n) + 1e-8)</c>, shaped <c>[K, H, W]</c> (or
    /// <c>[B, K, H, W]</c>) at the input resolution; its argmax is the semantic map. In ONNX mode the graph must
    /// emit two outputs, in order: the class logits <c>[B, N, K + 1]</c> and the cluster (mask) logits
    /// <c>[B, N, H, W]</c>.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    /// <remarks>A loss configured after construction replaces the set-prediction objective, as the constructor's does.</remarks>
    private protected override void OnLossFunctionConfigured(ILossFunction<T> lossFunction) => _lossFunction = lossFunction;

    /// <summary>
    /// Trains with kMaX-DeepLab's loss (Hungarian matching, PQ-style loss, mask-ID cross-entropy, pixel-wise instance
    /// discrimination and the auxiliary semantic loss) when no loss function was given to the constructor.
    /// </summary>
    /// <remarks>
    /// The target is the semantic segmentation <c>[B, K, H, W]</c> (or a <c>[B, H, W]</c> class-index map); every class
    /// present in an image is one ground-truth segment. A caller-supplied loss function is applied to the semantic
    /// scores instead, through the standard step.
    /// </remarks>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
    {
        if (!_usesSetPredictionLoss) return false;
        if (!_useNativeMode) throw new NotSupportedException("Training is not supported in ONNX inference mode.");
        TrainWithCustomObjective(input, expected, SetPredictionLoss);
        return true;
    }

    /// <inheritdoc />
    // The condition under which the rule above takes the step.
    private protected override bool LearningRuleTakesStep(Tensor<T> input, Tensor<T> expected)
        => _usesSetPredictionLoss;

    /// <summary>
    /// kMaX-DeepLab's training loss of one batch, recomputed from the input: for every decoder stage's prediction and
    /// the final one, <c>w_PQ * L_PQ + w_ID * L_maskID + w_insdis * L_insdis</c> (each matched on its own), plus
    /// <c>w_sem * L_semantic</c> of the auxiliary semantic head.
    /// </summary>
    /// <remarks>
    /// The cluster logits and pixel features of every prediction are bilinearly upsampled to the input (the pixel
    /// features re-normalized) before they meet the ground truth. The Hungarian matching of the final prediction
    /// assigns the supervision of every prediction (Yu et al. 2022, Sec. 4.1; deeplab2's MaXDeepLabLoss), and the
    /// instance discrimination loss reads the same sampled pixels for every prediction of an image.
    /// </remarks>
    internal Tensor<T> SetPredictionLoss(Tensor<T> input, Tensor<T> expected)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (expected is null) throw new ArgumentNullException(nameof(expected));
        bool hasBatch = input.Rank == 4;
        var batched = hasBatch ? input : AddBatchDimension(input);
        var target = hasBatch ? expected : Engine.Reshape(expected, new[] { 1 }.Concat(expected.Shape.ToArray()).ToArray());
        var decoded = Decode(batched, includeSemantic: _lossSettings.SemanticWeight > 0);
        int b = batched.Shape[0], h = decoded.Height, w = decoded.Width;
        var segments = Common.MaskSetPredictionLoss.SemanticSegments(target, _numClasses, b, h, w);
        var settings = _lossSettings;

        int[][]? instanceSamples = settings.InstanceDiscriminationWeight > 0
            ? segments.Select(s => Common.MaskSetPredictionLoss.SamplePixels(
                s, settings.InstanceDiscriminationSampleCount, settings.InstanceDiscriminationSampleTemperature, _lossRandom)).ToArray()
            : null;
        var discriminationWeight = NumOps.FromDouble(settings.InstanceDiscriminationWeight / b);
        var final = decoded.Predictions[decoded.Predictions.Count - 1];
        var finalMasks = ToInputResolution(final.MaskLogits, final.Height, final.Width, h, w);
        var matchings = Common.MaskSetPredictionLoss.KMaXMatching(final.ClassLogits, finalMasks, segments);
        Tensor<T>? total = null;
        foreach (var prediction in decoded.Predictions)
        {
            var masks = ReferenceEquals(prediction, final)
                ? finalMasks
                : ToInputResolution(prediction.MaskLogits, prediction.Height, prediction.Width, h, w);
            var term = Common.MaskSetPredictionLoss.KMaX(prediction.ClassLogits, masks, segments, settings, matchings);
            if (instanceSamples is not null && prediction.PixelFeatures is not null)
            {
                var upsampled = ToInputResolution(prediction.PixelFeatures, prediction.Height, prediction.Width, h, w);
                int d = upsampled.Shape[1];
                Tensor<T>? discrimination = null;
                for (int i = 0; i < b; i++)
                {
                    var image = b == 1
                        ? Engine.Reshape(upsampled, new[] { d, h * w })
                        : Engine.Reshape(Engine.TensorSlice(upsampled, new[] { i, 0, 0 }, new[] { 1, d, h * w }), new[] { d, h * w });
                    var sampled = instanceSamples[i];
                    if (sampled.Length > 0)
                    {
                        var index = new Tensor<int>(sampled, new[] { sampled.Length });
                        var selected = Engine.TensorIndexSelect(image, index, 1);
                        var normalized = Common.MaskClassificationOps.NormalizeAxis(selected, 0);
                        var loss = Common.MaskSetPredictionLoss.InstanceDiscrimination(
                            normalized, segments[i], sampled, settings.InstanceDiscriminationTemperature, alreadySelected: true);
                        discrimination = discrimination is null ? loss : Engine.TensorAdd(discrimination, loss);
                    }
                }

                if (discrimination is not null)
                    term = Engine.TensorAdd(term, Engine.TensorMultiplyScalar(discrimination, discriminationWeight));
            }

            total = total is null ? term : Engine.TensorAdd(total, term);
        }

        if (total is null) throw new InvalidOperationException("kMaX-DeepLab's decoder produced no prediction.");
        if (decoded.SemanticLogits is not null && settings.SemanticWeight > 0)
        {
            var semantic = decoded.SemanticLogits;
            int k = semantic.Shape[1], sh = semantic.Shape[2], sw = semantic.Shape[3];
            var logits = ToInputResolution(Engine.Reshape(semantic, new[] { b, k, sh * sw }), sh, sw, h, w);
            Tensor<T>? semanticLoss = null;
            for (int i = 0; i < b; i++)
            {
                var sampled = Common.MaskSetPredictionLoss.SamplePixels(
                    segments[i], settings.SemanticSampleCount, settings.SemanticSampleTemperature, _lossRandom);
                var image = b == 1
                    ? Engine.Reshape(logits, new[] { k, h * w })
                    : Engine.Reshape(Engine.TensorSlice(logits, new[] { i, 0, 0 }, new[] { 1, k, h * w }), new[] { k, h * w });
                var loss = Common.MaskSetPredictionLoss.SemanticCrossEntropy(image, segments[i], sampled);
                semanticLoss = semanticLoss is null ? loss : Engine.TensorAdd(semanticLoss, loss);
            }

            if (semanticLoss is not null)
                total = Engine.TensorAdd(total, Engine.TensorMultiplyScalar(semanticLoss, NumOps.FromDouble(settings.SemanticWeight / b)));
        }

        return total;
    }

    /// <summary>The pixel decoder's layers, in model order.</summary>
    /// <remarks>A method, not a property, for the reason <see cref="GetDecoderLayers"/> gives.</remarks>
    internal IReadOnlyList<ILayer<T>> GetPixelDecoderLayers()
        => _useNativeMode ? Layers.Skip(_encoderLayerEnd).Take(_pixelDecoderEnd - _encoderLayerEnd).ToList() : new List<ILayer<T>>();

    /// <summary>The decoder's layers (the initial centers, every stage and the final heads), in model order.</summary>
    /// <remarks>A method, not a property: the layers already live in <c>Layers</c>, and a layer-collection property
    /// would be surfaced a second time by the parameter generator.</remarks>
    internal IReadOnlyList<ILayer<T>> GetDecoderLayers()
        => _useNativeMode
            ? Layers.Skip(DecoderStart).Take(Common.KMaXTransformerDecoder.LayerCount(_kMeansIterations)).ToList()
            : new List<ILayer<T>>();

    #endregion

    #region Private Methods
    /// <summary>Backbone stages the pixel decoder reads: strides 4, 8, 16 and 32 (Yu et al. 2022, Fig. 2).</summary>
    private const int PyramidLevels = 4;

    /// <summary>Index of the auxiliary semantic decoder's first layer, after the backbone and the pixel decoder.</summary>
    private int SemanticDecoderStart => _pixelDecoderEnd;

    /// <summary>Index of the kMaX decoder's first layer (the initial cluster centers).</summary>
    private int DecoderStart => SemanticDecoderStart + Common.PanopticDeepLabSemanticDecoder.LayerCount(_semanticShape);

    /// <summary>The auxiliary semantic decoder's and head's layers, in model order.</summary>
    /// <remarks>A method, not a property, for the reason <see cref="GetDecoderLayers"/> gives.</remarks>
    internal IReadOnlyList<ILayer<T>> GetSemanticDecoderLayers()
        => _useNativeMode
            ? Layers.Skip(SemanticDecoderStart).Take(Common.PanopticDeepLabSemanticDecoder.LayerCount(_semanticShape)).ToList()
            : new List<ILayer<T>>();

    /// <summary>Channel widths of the four backbone pyramid stages (<c>res2..stage5</c>).</summary>
    internal IReadOnlyList<int> BackboneStageChannels => _channelDims;

    /// <summary>
    /// Runs this model's configured auxiliary semantic decoder and head over multi-scale backbone
    /// <paramref name="stages"/> (<c>[B, C, h, w]</c>, finest first; ASPP reads <c>stages[stages.Count - 1]</c>).
    /// </summary>
    internal Tensor<T> RunSemanticDecoder(IReadOnlyList<Tensor<T>> stages)
        => Common.PanopticDeepLabSemanticDecoder.Run(Layers, SemanticDecoderStart, _semanticShape, stages);

    private static (Common.KMaXDecoderShape Shape, Common.SemanticDecoderShape Semantic, Common.KMaXLossSettings Loss, Random Random)
        DecoderSettings(KMaXDeepLabOptions options, int pixelDim, int? lossSeed)
    {
        if (options.QueryDimension < 2 || options.QueryDimension % 2 != 0)
            throw new ArgumentException("QueryDimension must be a positive even number (the keys take half of it).", nameof(options));
        if (options.NumAttentionHeads < 1 || (options.QueryDimension / 2) % options.NumAttentionHeads != 0)
            throw new ArgumentException("NumAttentionHeads must divide QueryDimension / 2.", nameof(options));
        if (options.FeedForwardDimension < 1)
            throw new ArgumentException("FeedForwardDimension must be positive.", nameof(options));
        if (options.PixelHeadDimension < 1)
            throw new ArgumentException("PixelHeadDimension must be positive.", nameof(options));
        if (!(options.VoidPriorProbability > 0 && options.VoidPriorProbability < 1))
            throw new ArgumentException("VoidPriorProbability must lie in (0, 1).", nameof(options));
        if (options.SemanticAtrousRates is null || options.SemanticLowLevelProjections is null)
            throw new ArgumentException("SemanticAtrousRates and SemanticLowLevelProjections must be set.", nameof(options));
        if (options.SemanticLowLevelProjections.Length > PyramidLevels)
            throw new ArgumentException(
                $"SemanticLowLevelProjections can fuse at most {PyramidLevels} backbone stages.", nameof(options));
        if (!(options.PanopticQualityLossWeight >= 0) || !(options.MaskIdLossWeight >= 0)
            || !(options.InstanceDiscriminationLossWeight >= 0) || !(options.SemanticLossWeight >= 0))
            throw new ArgumentException("The loss weights must be non-negative.", nameof(options));
        if (!(options.InstanceDiscriminationTemperature > 0) || !(options.InstanceDiscriminationSampleTemperature >= 0)
            || !(options.SemanticSampleTemperature >= 0))
            throw new ArgumentException(
                "The instance discrimination temperature must be positive and the sampling temperatures non-negative.", nameof(options));
        if (options.InstanceDiscriminationSampleCount < 1 || options.SemanticSampleCount < 1)
            throw new ArgumentException("The auxiliary losses must sample at least one pixel.", nameof(options));
        var shape = new Common.KMaXDecoderShape(pixelDim, options.QueryDimension, options.NumAttentionHeads,
            options.FeedForwardDimension, options.NumClasses + 1, options.PixelHeadDimension, options.VoidPriorProbability);
        // The shape validates the semantic decoder widths, rates and dropout.
        var semantic = new Common.SemanticDecoderShape(options.SemanticAsppDimension, options.SemanticAtrousRates,
            options.SemanticDecoderDimension, options.SemanticLowLevelProjections, options.SemanticHeadDimension,
            // deeplab2's auxiliary semantic head predicts the classes plus void (num_classes + 1); void is never a target.
            options.NumClasses + 1, options.SemanticAsppDropRate);

        var loss = new Common.KMaXLossSettings
        {
            PanopticQualityWeight = options.PanopticQualityLossWeight,
            MaskIdWeight = options.MaskIdLossWeight,
            InstanceDiscriminationWeight = options.InstanceDiscriminationLossWeight,
            InstanceDiscriminationTemperature = options.InstanceDiscriminationTemperature,
            InstanceDiscriminationSampleCount = options.InstanceDiscriminationSampleCount,
            InstanceDiscriminationSampleTemperature = options.InstanceDiscriminationSampleTemperature,
            SemanticWeight = options.SemanticLossWeight,
            SemanticSampleCount = options.SemanticSampleCount,
            SemanticSampleTemperature = options.SemanticSampleTemperature,
        };
        var random = lossSeed is int seed
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        return (shape, semantic, loss, random);
    }

    private static (int NumClusters, int PixelDim, int Iterations) ValidateHead(KMaXDeepLabOptions options)
    {
        if (options.NumClusterCenters < 1)
            throw new ArgumentException("NumClusterCenters must be positive.", nameof(options));
        if (options.PixelEmbeddingDimension < 1)
            throw new ArgumentException("PixelEmbeddingDimension must be positive.", nameof(options));
        if (options.NumKMeansIterations < 1)
            throw new ArgumentException("NumKMeansIterations must be positive.", nameof(options));
        return (options.NumClusterCenters, options.PixelEmbeddingDimension, options.NumKMeansIterations);
    }

    /// <summary>
    /// The final mask-classification heads of a batched image: class logits <c>[B, N, K + 1]</c> and cluster logits
    /// <c>[B, N, H*W]</c> at the input resolution.
    /// </summary>
    private (Tensor<T> ClassLogits, Tensor<T> MaskLogits, int Height, int Width) Heads(Tensor<T> batched)
    {
        var decoded = Decode(batched, includeSemantic: false); // inference never reads the auxiliary semantic head
        var final = decoded.Predictions[decoded.Predictions.Count - 1];
        return (final.ClassLogits,
            ToInputResolution(final.MaskLogits, final.Height, final.Width, decoded.Height, decoded.Width),
            decoded.Height, decoded.Width);
    }

    /// <summary>The decoder's predictions and the auxiliary semantic logits of a batched image.</summary>
    private sealed class DecodedImage
    {
        internal DecodedImage(IReadOnlyList<Common.KMaXPrediction<T>> predictions, Tensor<T>? semanticLogits, int height, int width)
        {
            Predictions = predictions;
            SemanticLogits = semanticLogits;
            Height = height;
            Width = width;
        }

        internal IReadOnlyList<Common.KMaXPrediction<T>> Predictions { get; }
        internal Tensor<T>? SemanticLogits { get; }
        internal int Height { get; }
        internal int Width { get; }
    }

    /// <summary>
    /// Runs the backbone, the pixel decoder and the kMaX decoder on a batched image.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The pixel decoder is a top-down pathway over the backbone's stride-4, 8, 16 and 32 stages. The kMaX decoder's
    /// stages read its stride-32, 16 and 8 features, coarse to fine (with the default six stages, two per scale), and
    /// the final predictor reads the stride-4 features (Yu et al. 2022, Sec. 3.3). The auxiliary semantic decoder
    /// (<see cref="Common.PanopticDeepLabSemanticDecoder"/>) runs an ASPP on the stride-32 backbone stage and fuses the
    /// stride-8 and stride-4 backbone stages, as deeplab2's kMaX-DeepLab does (its <c>feature_semantic</c> is the
    /// backbone's <c>stage5</c>). In ONNX mode the graph's final heads are the only prediction.
    /// </para>
    /// <para>
    /// The decoded image's size is always the input's: a graph whose masks are at a stride keeps that size on its
    /// prediction, so <see cref="Heads"/> upsamples the masks to the stride-1 output the contract declares.
    /// </para>
    /// </remarks>
    /// <param name="batched">The batched image <c>[B, C, H, W]</c>.</param>
    /// <param name="includeSemantic">Whether to run the auxiliary semantic decoder; only its loss reads it.</param>
    private DecodedImage Decode(Tensor<T> batched, bool includeSemantic)
    {
        if (!_useNativeMode)
        {
            var (classLogits, maskLogits, h, w) = OnnxHeads(batched);
            return new DecodedImage(
                new[] { new Common.KMaXPrediction<T>(classLogits, maskLogits, null, h, w) }, null,
                batched.Shape[2], batched.Shape[3]);
        }

        int b = batched.Shape[0], height = batched.Shape[2], width = batched.Shape[3];
        // deeplab2 maps the image to [-1, 1] "in the same way as Inception" before the encoder (model/kmax_deeplab.py,
        // KMaXDeepLab.call: input_tensor / 127.5 - 1.0 on 0..255 pixels), which is 2x - 1 on this model's 0..1 pixels.
        var scaled = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(batched, NumOps.FromDouble(2.0)), NumOps.FromDouble(-1.0));
        var stages = BackboneStages(scaled);                                                          // finest first
        var pixelDecoder = _pixelDecoder ?? throw new InvalidOperationException("The pixel decoder is not initialized.");
        var flat = pixelDecoder.Forward(stages).Select(level => (                                     // coarsest first
            Features: Engine.Reshape(level, new[] { b, level.Shape[1], level.Shape[2] * level.Shape[3] }),
            Height: level.Shape[2], Width: level.Shape[3])).ToList();
        // The decoder stages read the stride-32, 16 and 8 outputs, coarsest first; the final predictor the stride-4 output.
        var decoderScales = flat.Count == 1 ? flat : flat.Take(Math.Min(3, flat.Count - 1)).ToList();
        var finest = flat[flat.Count - 1];
        var predictions = Common.KMaXTransformerDecoder.Run(
            Layers, DecoderStart, _decoderShape, decoderScales, _kMeansIterations,
            finest.Features, finest.Height, finest.Width, _numClusters);
        var semanticLogits = includeSemantic
            ? RunSemanticDecoder(stages) // [B, K, h4, w4]
            : null;
        return new DecodedImage(predictions, semanticLogits, height, width);
    }

    /// <summary>
    /// The auxiliary semantic head's logits <c>[B, K + 1, h, w]</c> for an image (training-only; inference never runs
    /// the head). Test access to the head the semantic loss supervises.
    /// </summary>
    internal Tensor<T> AuxiliarySemanticLogits(Tensor<T> image)
    {
        if (!_useNativeMode) throw new NotSupportedException("The auxiliary semantic head is not part of an ONNX graph.");
        var batched = image.Rank == 4 ? image : AddBatchDimension(image);
        return Decode(batched, includeSemantic: true).SemanticLogits
            ?? throw new InvalidOperationException("The auxiliary semantic head produced no logits.");
    }

    /// <summary>The backbone's stride-4 to stride-32 stages (finest first); a supplied backbone's last four stages.</summary>
    private List<Tensor<T>> BackboneStages(Tensor<T> batched)
    {
        if (_backbone is not null) return _backbone.Forward(batched);
        var (_, taps) = Common.FeaturePyramidOps.RunAndTapStages(Layers, 0, _encoderLayerEnd, batched);
        if (taps.Count == 0)
            throw new InvalidOperationException("kMaX-DeepLab's backbone produced no [B, C, H, W] feature map.");
        return taps.Skip(Math.Max(0, taps.Count - PyramidLevels)).ToList();
    }

    /// <summary>Bilinearly upsamples <c>[B, C, h * w]</c> to <c>[B, C, H * W]</c> (unchanged when the sizes match).</summary>
    private Tensor<T> ToInputResolution(Tensor<T> flat, int h, int w, int height, int width)
    {
        if (h == height && w == width) return flat;
        int b = flat.Shape[0], c = flat.Shape[1];
        var upsampled = Engine.Interpolate(
            Engine.Reshape(flat, new[] { b, c, h, w }), new[] { height, width }, InterpolateMode.Bilinear, false);
        return Engine.Reshape(upsampled, new[] { b, c, height * width });
    }

    /// <summary>The two heads read from the ONNX graph's outputs (class logits, then cluster logits).</summary>
    private (Tensor<T> ClassLogits, Tensor<T> MaskLogits, int Height, int Width) OnnxHeads(Tensor<T> batched)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        var inputData = new float[batched.Length];
        NumOps.ToFloatSpan(batched.Data.Span.Slice(0, batched.Length), inputData);
        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, batched._shape);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "images";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) };
        using var results = _onnxSession.Run(inputs);
        var outputs = results.Select(result => result.AsTensor<float>()).ToList();
        if (outputs.Count < 2)
            throw new InvalidOperationException(
                "A kMaX-DeepLab ONNX graph must emit the class logits [B, N, K + 1] and the cluster logits [B, N, H, W].");

        var classLogits = ReadOnnx(outputs[0]);
        var masks = ReadOnnx(outputs[1]);
        if (classLogits.Rank != 3 || masks.Rank != 4 || masks.Shape[1] != classLogits.Shape[1] || classLogits.Shape[2] != _numClasses + 1)
            throw new InvalidOperationException(
                $"The ONNX outputs must be [B, N, {_numClasses + 1}] class logits and [B, N, H, W] cluster logits.");
        int b = masks.Shape[0], n = masks.Shape[1], h = masks.Shape[2], w = masks.Shape[3];
        return (classLogits, Engine.Reshape(masks, new[] { b, n, h * w }), h, w);
    }

    private Tensor<T> ReadOnnx(OnnxTensors.Tensor<float> tensor)
    {
        var data = new T[tensor.Length];
        NumOps.FromFloatSpan(tensor.ToDenseTensor().Buffer.Span, data);
        return new Tensor<T>(tensor.Dimensions.ToArray(), new Vector<T>(data));
    }

    /// <summary>MaskFormer semantic inference as log scores <c>[B, K, H, W]</c>.</summary>
    private Tensor<T> SemanticScores(Tensor<T> classLogits, Tensor<T> maskLogits, int h, int w)
    {
        int b = classLogits.Shape[0], n = classLogits.Shape[1];
        var classProbabilities = Engine.TensorSlice(
            Engine.TensorSoftmax(classLogits, 2), new[] { 0, 0, 0 }, new[] { b, n, _numClasses });
        var maskProbabilities = SoftmaxOverClusters(maskLogits);
        return Common.MaskClassificationOps.SemanticLogScores(classProbabilities, maskProbabilities, h, w);
    }

    /// <summary>
    /// Softmax of mask logits <c>[B, N, HW]</c> over the clusters (axis 1), computed over the last axis of the
    /// <c>[B, HW, N]</c> permutation, where the engine walks contiguous rows rather than striding the block per pixel.
    /// </summary>
    private Tensor<T> SoftmaxOverClusters(Tensor<T> maskLogits)
        => Engine.TensorPermute(Engine.TensorSoftmax(Engine.TensorPermute(maskLogits, new[] { 0, 2, 1 }), 2), new[] { 0, 2, 1 });

    /// <summary>
    /// The analytic parameter count of the paper network for <paramref name="options"/>, by component: the backbone, the
    /// pixel decoder, the transformer decoder with its heads (stages reading the stride-32, 16 and 8 pixel-decoder
    /// outputs, the final predictor the stride-4 output) and the auxiliary semantic decoder (ASPP on res5, fusions of
    /// res3 and res2), which only training uses.
    /// </summary>
    internal static (long Backbone, long PixelDecoder, long TransformerDecoder, long AuxiliarySemantic) ParameterCountBreakdown(
        KMaXDeepLabOptions options, int inputChannels = 3)
    {
        var (backbone, channels, pixelDecoder) = ArchitectureSettings(options, inputChannels);
        var (_, pixelDim, stages) = ValidateHead(options);
        var (decoder, semantic, _, _) = DecoderSettings(options, pixelDim, options.Seed);
        var scales = Enumerable.Range(0, 3).Select(pixelDecoder.OutputChannels).ToArray();
        var stageInputs = Enumerable.Range(0, stages).Select(t => scales[t * scales.Length / stages]).ToArray();
        return (backbone.ParameterCount(),
            pixelDecoder.ParameterCount(channels),
            Common.KMaXTransformerDecoder.ParameterCount(decoder, options.NumClusterCenters, stageInputs,
                pixelDecoder.OutputChannels(KMaXPixelDecoderShape.Stages - 1)),
            semantic.ParameterCount(channels[3], new[] { channels[1], channels[0] }.Take(options.SemanticLowLevelProjections.Length).ToArray()));
    }

    private static (Common.MultiScaleBackboneConfiguration Backbone, int[] Channels, KMaXPixelDecoderShape PixelDecoder)
        ArchitectureSettings(KMaXDeepLabOptions options, int inputChannels)
    {
        // deeplab2's kMaX-DeepLab backbones: torchvision-style ResNet-50 and ConvNeXt-L (192 wide, 3-3-27-3).
        var backbone = options.ModelSize == KMaXDeepLabModelSize.ConvNeXtLarge
            ? Common.MultiScaleBackboneConfiguration.ConvNeXt(192, new[] { 3, 3, 27, 3 }, inputChannels)
            // deeplab2 trains the backbone's BatchNorm (sync BN), unlike detectron2's FrozenBatchNorm.
            : Common.MultiScaleBackboneConfiguration.ResNet(new[] { 3, 4, 6, 3 }, inputChannels) with { FrozenBatchNorm = false };
        var pixelDecoder = new KMaXPixelDecoderShape(
            (int[])(options.PixelDecoderLayers ?? throw new ArgumentException("PixelDecoderLayers must be set.", nameof(options))).Clone(),
            (int[])(options.PixelDecoderChannels ?? throw new ArgumentException("PixelDecoderChannels must be set.", nameof(options))).Clone());
        pixelDecoder.Validate();
        return (backbone, backbone.Channels, pixelDecoder);
    }

    /// <summary>
    /// Forward pass: backbone, multi-scale pixel decoder, kMaX decoder and MaskFormer semantic inference.
    /// </summary>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4; if (!hasBatch) input = AddBatchDimension(input);
        var (classLogits, maskLogits, h, w) = Heads(input);
        var scores = SemanticScores(classLogits, maskLogits, h, w);
        if (!hasBatch) scores = RemoveBatchDimension(scores); return scores;
    }

    /// <summary>
    /// The training forward for a caller-supplied loss: the same semantic scores <see cref="Forward"/> returns (the
    /// layers are not a sequential chain, so the base layer walk would train a different tensor). The layer seeds
    /// are wired first, as the base does. The set-prediction objective reads the decoder directly instead.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        EnsureLayerRandomSeedsWired();
        return Forward(input);
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input) => Forward(input);
    #endregion

    #region Abstract Implementation
    /// <summary>
    /// Initializes the backbone, the pixel decoder and the kMaX decoder's learnable parts.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In native mode, builds the neural network layers.
    /// In ONNX mode, no layers are created.
    /// </para>
    /// <para>
    /// After the backbone (or the architecture's own layers, which then act as the backbone) come the pixel
    /// decoder's four lateral 1x1 convolutions and four output 3x3 convolutions (to the D-wide pixel features), the
    /// auxiliary semantic decoder and head (<see cref="Common.PanopticDeepLabSemanticDecoder"/>: ASPP, two low-level
    /// fusions and the depthwise-separable head) and the kMaX transformer decoder
    /// (<see cref="Common.KMaXTransformerDecoder"/>: the learnable initial cluster centers, every decoder stage's
    /// projections and BatchNorms, and the final class and mask heads).
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) { ClearLayers(); return; }
        IReadOnlyList<int> stageChannels;
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            _encoderLayerEnd = Architecture.Layers.Count;
            stageChannels = ProbeSuppliedBackbone();
        }
        else
        {
            // deeplab2's kMaX-DeepLab backbone (ResNet-50 or ConvNeXt-L), tapped at strides 4, 8, 16 and 32 (the
            // Mask2Former family's MultiScaleBackbones).
            var backboneLayers = new List<LayerBase<T>>();
            _backbone = Common.MultiScaleBackbones.Create(Engine, backboneLayers, _backboneConfiguration,
                AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
            Layers.AddRange(backboneLayers);
            _encoderLayerEnd = backboneLayers.Count;
            stageChannels = _backbone.Channels;
        }

        var pixelDecoderLayers = new List<ILayer<T>>();
        _pixelDecoder = new KMaXPixelDecoder<T>(pixelDecoderLayers, _pixelDecoderShape, stageChannels);
        Layers.AddRange(pixelDecoderLayers);
        _pixelDecoderEnd = Layers.Count;
        Layers.AddRange(Common.PanopticDeepLabSemanticDecoder.CreateLayers<T>(_semanticShape));
        // The final predictor reads the stride-4 stage output (four times the last stage's base width).
        Layers.AddRange(Common.KMaXTransformerDecoder.CreateLayers<T>(_decoderShape, _kMeansIterations,
            _pixelDecoderShape.OutputChannels(KMaXPixelDecoderShape.Stages - 1)));
    }

    private bool _lazyShapesResolved;

    /// <summary>
    /// The stage widths of a backbone supplied through <c>Architecture.Layers</c> (finest first, at most four): one
    /// probe forward at the input size, which the pixel decoder's width-dependent projections need at construction.
    /// </summary>
    private IReadOnlyList<int> ProbeSuppliedBackbone()
    {
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using (InferenceMode.Enter())
        {
            var (_, taps) = Common.FeaturePyramidOps.RunAndTapStages(Layers, 0, _encoderLayerEnd,
                new Tensor<T>(new[] { 1, _channels, _height, _width }));
            if (taps.Count == 0)
                throw new InvalidOperationException("kMaX-DeepLab's backbone produced no [B, C, H, W] feature map.");
            return taps.Skip(Math.Max(0, taps.Count - PyramidLevels)).Select(t => t.Shape[1]).ToList();
        }
    }

    /// <summary>
    /// Resolves the lazy layers through the real multi-scale forward: the pixel decoder reads backbone stages, not
    /// its sequential predecessor, so the base class's sequential shape walk would size it wrongly.
    /// </summary>
    protected override void ResolveLazyLayerShapes()
    {
        if (_lazyShapesResolved) return;
        if (Layers is null || Layers.Count == 0) return;
        if (!_useNativeMode) { _lazyShapesResolved = true; return; }
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        bool restoreTraining = IsTrainingMode;
        if (restoreTraining)
        {
            foreach (var layer in Layers) layer.SetTrainingMode(false);
        }
        try
        {
            using (InferenceMode.Enter())
            {
                // The auxiliary semantic decoder is included: inference skips it, so a probe through Forward left its
                // lazy convolutions unsized, and the parameter vector grew on the first training step. Every layer in
                // KMaXDeepLab sizes weights by channel count rather than spatial extent, so capping the probe at 32x32
                // preserves all four backbone pyramid levels without allocating full-resolution 640x640 feature maps.
                int probeHeight = Architecture.Layers is { Count: > 0 } || _height <= 32 ? _height : 32;
                int probeWidth = Architecture.Layers is { Count: > 0 } || _width <= 32 ? _width : 32;
                Decode(new Tensor<T>([1, _channels, probeHeight, probeWidth]), includeSemantic: true);
            }
        }
        finally
        {
            if (restoreTraining)
            {
                foreach (var layer in Layers) layer.SetTrainingMode(true);
            }
        }
        _lazyShapesResolved = true;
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
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "KMaXDeepLab" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "ModelSize", _modelSize.ToString() }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };
    #endregion

    #region IPanopticSegmentation Implementation
    // NumClasses, InputHeight, InputWidth, IsOnnxMode, Segment, NumStuffClasses and NumThingClasses
    // all come from the base; only the model-specific override remains.

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// kMaX-DeepLab's panoptic post-processing on the input-resolution cluster masks (softmax over the clusters):
    /// clusters are visited by class score times mask score, become segments when their class score clears the
    /// thing or stuff threshold and most of their mask is still free, and stuff of one class merges.
    /// </para>
    /// </remarks>
    public override PanopticSegmentationResult<T> SegmentPanoptic(Tensor<T> image)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        var batched = image.Rank == 4 ? image : AddBatchDimension(image);
        if (batched.Shape[0] != 1) throw new ArgumentException("SegmentPanoptic takes a single image.", nameof(image));
        // The post-processing runs under the same gradient suppression as the heads, so a caller's tape records none of it.
        return RunInEvaluationMode(() =>
        {
            var (classLogits, maskLogits, h, w) = Heads(batched);
            int clusters = classLogits.Shape[1]; // an ONNX graph may decode a different query count than the options
            var classProbabilities = Engine.Reshape(Engine.TensorSoftmax(classLogits, 2), new[] { clusters, _numClasses + 1 });
            var maskProbabilities = Engine.Reshape(SoftmaxOverClusters(maskLogits), new[] { clusters, h, w });
            var settings = new Common.KMaXPanopticSettings(
                _options.ClassThresholdThing, _options.ClassThresholdStuff, _options.PixelConfidenceThreshold,
                _options.OverlapThreshold, _options.ReorderClassWeight, _options.ReorderMaskWeight);
            return Common.MaskClassificationOps.MergeKMaX(classProbabilities, maskProbabilities, ThingClassFlags(), settings);
        });
    }

    private bool[] ThingClassFlags()
    {
        var flags = new bool[_numClasses];
        for (int c = NumStuffClasses; c < _numClasses; c++) flags[c] = true;
        return flags;
    }
    #endregion
}

/// <summary>
/// The widths and depths of kMaX-DeepLab's pixel decoder (deeplab2 <c>model/pixel_decoder/kmax.py</c>; the PyTorch
/// port's <c>kMaXPixelDecoder</c>): four stages from stride 32 to stride 4, axial-attention block groups at strides 32
/// and 16 and bottleneck block groups at strides 8 and 4.
/// </summary>
/// <param name="Layers">Blocks per stage (<c>DEC_LAYERS</c>, [1, 5, 1, 1]).</param>
/// <param name="Channels">Base filters per stage (<c>DEC_CHANNELS</c>, [512, 256, 128, 64]); a stage outputs four times
/// its base filters.</param>
internal sealed record KMaXPixelDecoderShape(int[] Layers, int[] Channels)
{
    /// <summary>The decoder's stages (strides 32, 16, 8 and 4).</summary>
    internal const int Stages = 4;

    /// <summary>The leading stages built from axial-attention blocks (<c>LAYER_TYPES</c> [axial, axial, bottleneck, bottleneck]).</summary>
    internal const int AxialStages = 2;

    /// <summary>Attention heads of every axial attention (8).</summary>
    internal const int Heads = 8;

    /// <summary>The longest axis an axial attention's relative positions cover (<c>MAX_SPAN</c>, 255).</summary>
    internal const int MaxSpan = 255;

    /// <summary>Rows of a relative-position table (<c>2 * MAX_SPAN - 1</c>).</summary>
    internal const int RelativePositions = 2 * MaxSpan - 1;

    internal void Validate()
    {
        if (Layers is null || Channels is null || Layers.Length != Stages || Channels.Length != Stages)
            throw new ArgumentException($"The kMaX pixel decoder takes {Stages} stage depths and {Stages} stage widths.");
        for (int s = 0; s < Stages; s++)
        {
            if (Layers[s] < 1 || Channels[s] < 1)
                throw new ArgumentException("Every kMaX pixel-decoder stage needs at least one block and one channel.");
            if (IsAxial(s) && Channels[s] % Heads != 0)
                throw new ArgumentException($"The axial stages' widths must be multiples of {Heads} (the attention heads).");
        }
    }

    internal bool IsAxial(int stage) => stage < AxialStages;

    /// <summary>Output channels of a stage (its block group's last filter, four times the base).</summary>
    internal int OutputChannels(int stage) => 4 * Channels[stage];

    /// <summary>
    /// The decoder's parameters over backbone features of <paramref name="inputChannels"/> (finest first): per stage a
    /// channels-first LayerNorm, the ResizedFuse projections, then the blocks (shortcut, conv1, the axial attentions or
    /// the 3x3 convolution, and conv3, each bias-free with BN; an axial attention adds its Q/K/V projection with BN, the
    /// three 509-row relative-position tables, and the similarity and output BNs).
    /// </summary>
    internal long ParameterCount(IReadOnlyList<int> inputChannels)
    {
        int n = Math.Min(Stages, inputChannels.Count), first = Stages - n;
        long total = 0;
        for (int k = 0; k < n; k++)
        {
            int s = first + k;
            long inC = inputChannels[inputChannels.Count - 1 - k], c = Channels[s], o = OutputChannels(s);
            total += 2 * inC;
            if (k > 0)
            {
                long low = OutputChannels(s - 1);
                if (low != c) total += low * c + 2 * c;
                if (inC != c) total += inC * c + 2 * c;
            }

            for (int j = 0; j < Layers[s]; j++)
            {
                long inplanes = j > 0 ? o : k == 0 ? inC : c;
                if (inplanes != o) total += inplanes * o + 2 * o;
                long f0 = IsAxial(s) ? 2 * c : c;
                total += inplanes * f0 + 2 * f0;
                long middle;
                if (IsAxial(s))
                {
                    long key = c, value = 2 * c;
                    foreach (var axisIn in new[] { f0, value })
                        total += axisIn * (2 * key + value) + 2 * (2 * key + value)
                                 + (long)RelativePositions * (2 * key / Heads + value / Heads) + 2 * 3 * Heads + 2 * 2 * value;
                    middle = value;
                }
                else
                {
                    total += f0 * c * 9 + 2 * c;
                    middle = c;
                }

                total += middle * o + 2 * o;
            }
        }

        return total;
    }
}

/// <summary>
/// kMaX-DeepLab's pixel decoder (Yu et al. 2022, Sec. 3.3; deeplab2 <c>kmax.py</c>), built from standard layers held in
/// the model's layer list.
/// </summary>
/// <remarks>
/// <para>
/// From the coarsest backbone stage (res5) down, each stage LayerNorms its backbone features (channels first), fuses
/// them with the upsampled previous stage (<c>ResizedFuse</c>: GELU, 1x1 conv + BN on each side whose width differs,
/// bilinear upsampling with <c>align_corners</c> when the coarse width is odd) and runs its block group. A block is
/// <c>x = GELU(x)</c>, a 1x1 conv + BN shortcut when the width changes, conv1 (1x1 + BN + GELU), then either the 2D
/// axial attention (height axis, then width axis) and GELU, or a 3x3 conv + BN + GELU, then conv3 (1x1 + BN, zero
/// scale) added to the shortcut.
/// </para>
/// <para>
/// An axial attention projects Q/K/V (bias-free 1x1 + BN; K keys, 2K values, 8 heads), adds query- and key-side relative
/// position terms to the content similarity (each from a 509-row table indexed by <c>key - query + 254</c>; the three
/// similarities are batch-normed separately and summed), takes the softmax, and sums the retrieved content and the
/// retrieved value-position term, each batch-normed.
/// </para>
/// <para>
/// The stage outputs at strides 32, 16 and 8 feed the transformer decoder's stages; the stride-4 output feeds its final
/// predictor. A backbone with fewer than four stages runs the decoder's last stages.
/// </para>
/// </remarks>
internal sealed class KMaXPixelDecoder<T>
{
    private sealed class AxialAttention
    {
        internal AxialAttention(DenseLayer<T> qkv, BatchNormalizationLayer<T> qkvNorm, DenseLayer<T> queryRpe, DenseLayer<T> keyRpe,
            DenseLayer<T> valueRpe, BatchNormalizationLayer<T> similarityNorm, BatchNormalizationLayer<T> outputNorm, int keyDepth, int valueDepth)
        {
            Qkv = qkv; QkvNorm = qkvNorm; QueryRpe = queryRpe; KeyRpe = keyRpe; ValueRpe = valueRpe;
            SimilarityNorm = similarityNorm; OutputNorm = outputNorm; KeyDepth = keyDepth; ValueDepth = valueDepth;
        }

        internal DenseLayer<T> Qkv { get; }
        internal BatchNormalizationLayer<T> QkvNorm { get; }
        internal DenseLayer<T> QueryRpe { get; }
        internal DenseLayer<T> KeyRpe { get; }
        internal DenseLayer<T> ValueRpe { get; }
        internal BatchNormalizationLayer<T> SimilarityNorm { get; }
        internal BatchNormalizationLayer<T> OutputNorm { get; }
        internal int KeyDepth { get; }
        internal int ValueDepth { get; }
    }

    private sealed class Block
    {
        internal (ILayer<T> Conv, ILayer<T> Norm)? Shortcut { get; set; }
        internal (ILayer<T> Conv, ILayer<T> Norm) Conv1 { get; set; }
        internal AxialAttention? Height { get; set; }
        internal AxialAttention? Width { get; set; }
        internal (ILayer<T> Conv, ILayer<T> Norm)? Conv2 { get; set; }
        internal (ILayer<T> Conv, ILayer<T> Norm) Conv3 { get; set; }
    }

    private sealed class Stage
    {
        internal Stage(LayerNormalizationLayer<T> inputNorm) => InputNorm = inputNorm;

        internal LayerNormalizationLayer<T> InputNorm { get; }
        internal (ILayer<T> Conv, ILayer<T> Norm)? Low { get; set; }
        internal (ILayer<T> Conv, ILayer<T> Norm)? High { get; set; }
        internal List<Block> Blocks { get; } = new();
    }

    private readonly List<Stage> _stages = new();

    /// <summary>Creates the decoder over backbone features of <paramref name="inputChannels"/> (finest first), adding
    /// its layers to <paramref name="layers"/> in forward order.</summary>
    public KMaXPixelDecoder(List<ILayer<T>> layers, KMaXPixelDecoderShape shape, IReadOnlyList<int> inputChannels)
    {
        shape.Validate();
        int n = Math.Min(KMaXPixelDecoderShape.Stages, inputChannels.Count), first = KMaXPixelDecoderShape.Stages - n;
        if (n == 0) throw new ArgumentException("The kMaX pixel decoder needs at least one backbone stage.", nameof(inputChannels));
        TLayer Add<TLayer>(TLayer layer) where TLayer : ILayer<T> { layers.Add(layer); return layer; }
        (ILayer<T>, ILayer<T>) ConvBn(int input, int output, int kernel, bool zeroScale = false)
        {
            var conv = Add(ConvolutionalLayer<T>.WithInputDepth(input, output, kernel, 1, kernel / 2,
                new IdentityActivation<T>(), biasMode: BiasMode.Never));
            var norm = Add(Common.KMaXTransformerDecoder.SyncBatchNorm<T>(output));
            if (zeroScale) norm.ZeroInitGamma();
            return (conv, norm);
        }

        AxialAttention Axial(int key, int value)
        {
            const int h = KMaXPixelDecoderShape.Heads;
            return new AxialAttention(
                Add(new DenseLayer<T>(2 * key + value, biasMode: BiasMode.Never)), Add(Common.KMaXTransformerDecoder.SyncBatchNorm<T>(2 * key + value)),
                Add(new DenseLayer<T>(key / h, biasMode: BiasMode.Never)), Add(new DenseLayer<T>(key / h, biasMode: BiasMode.Never)),
                Add(new DenseLayer<T>(value / h, biasMode: BiasMode.Never)),
                Add(Common.KMaXTransformerDecoder.SyncBatchNorm<T>(3 * h)), Add(Common.KMaXTransformerDecoder.SyncBatchNorm<T>(2 * value)), key, value);
        }

        for (int k = 0; k < n; k++)
        {
            int s = first + k, inC = inputChannels[inputChannels.Count - 1 - k], c = shape.Channels[s], o = shape.OutputChannels(s);
            var stage = new Stage(Add(new LayerNormalizationLayer<T>(inC, 1e-6)));
            if (k > 0)
            {
                int low = shape.OutputChannels(s - 1);
                if (low != c) stage.Low = ConvBn(low, c, 1);
                if (inC != c) stage.High = ConvBn(inC, c, 1);
            }

            for (int j = 0; j < shape.Layers[s]; j++)
            {
                int inplanes = j > 0 ? o : k == 0 ? inC : c;
                var block = new Block();
                if (inplanes != o) block.Shortcut = ConvBn(inplanes, o, 1);
                int f0 = shape.IsAxial(s) ? 2 * c : c;
                block.Conv1 = ConvBn(inplanes, f0, 1);
                int middle;
                if (shape.IsAxial(s))
                {
                    block.Height = Axial(c, 2 * c);
                    block.Width = Axial(c, 2 * c);
                    middle = 2 * c;
                }
                else
                {
                    block.Conv2 = ConvBn(f0, c, 3);
                    middle = c;
                }

                block.Conv3 = ConvBn(middle, o, 1, zeroScale: true);
                stage.Blocks.Add(block);
            }

            _stages.Add(stage);
        }
    }

    /// <summary>Runs the decoder on backbone features (finest first); returns the stage outputs, coarsest first.</summary>
    public List<Tensor<T>> Forward(IReadOnlyList<Tensor<T>> features)
    {
        var engine = AiDotNetEngine.Current;
        if (features.Count < _stages.Count)
            throw new InvalidOperationException($"The kMaX pixel decoder was built for {_stages.Count} backbone stages; got {features.Count}.");
        var outputs = new List<Tensor<T>>(_stages.Count);
        Tensor<T>? x = null;
        for (int k = 0; k < _stages.Count; k++)
        {
            var stage = _stages[k];
            var high = ChannelLayerNorm(stage.InputNorm, features[_stages.Count - 1 - k]);
            if (x is null)
            {
                x = high;
            }
            else
            {
                // ResizedFuse.
                bool alignCorners = x.Shape[3] % 2 == 1;
                var low = stage.Low is { } lowConv ? Apply(lowConv, AiDotNet.Helpers.ActivationHelper.ExactGelu(x, engine)) : x;
                low = engine.Interpolate(low, new[] { high.Shape[2], high.Shape[3] }, InterpolateMode.Bilinear, alignCorners);
                if (stage.High is { } highConv) high = Apply(highConv, AiDotNet.Helpers.ActivationHelper.ExactGelu(high, engine));
                x = engine.TensorAdd(low, high);
            }

            foreach (var block in stage.Blocks) x = RunBlock(block, x);
            outputs.Add(x);
        }

        return outputs;
    }

    private static Tensor<T> Apply((ILayer<T> Conv, ILayer<T> Norm) convBn, Tensor<T> x) => convBn.Norm.Forward(convBn.Conv.Forward(x));

    private static Tensor<T> ChannelLayerNorm(LayerNormalizationLayer<T> norm, Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        int b = x.Shape[0], c = x.Shape[1], h = x.Shape[2], w = x.Shape[3];
        var rows = engine.Reshape(engine.TensorPermute(x, new[] { 0, 2, 3, 1 }), new[] { b * h * w, c });
        var normed = engine.Reshape(norm.Forward(rows), new[] { b, h, w, c });
        return engine.TensorPermute(normed, new[] { 0, 3, 1, 2 });
    }

    private static Tensor<T> RunBlock(Block block, Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        x = AiDotNet.Helpers.ActivationHelper.ExactGelu(x, engine);
        var shortcut = block.Shortcut is { } projection ? Apply(projection, x) : x;
        var y = AiDotNet.Helpers.ActivationHelper.ExactGelu(Apply(block.Conv1, x), engine);
        if (block.Height is not null && block.Width is not null)
            y = AiDotNet.Helpers.ActivationHelper.ExactGelu(Axial2D(block.Height, block.Width, y), engine);
        else if (block.Conv2 is { } conv2)
            y = AiDotNet.Helpers.ActivationHelper.ExactGelu(Apply(conv2, y), engine);
        y = Apply(block.Conv3, y);
        return engine.TensorAdd(y, shortcut);
    }

    /// <summary>AxialAttention2D: the height axis, then the width axis, of <c>[N, C, H, W]</c>.</summary>
    private static Tensor<T> Axial2D(AxialAttention height, AxialAttention width, Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        int n = x.Shape[0], c = x.Shape[1], h = x.Shape[2], w = x.Shape[3], v = height.ValueDepth;
        var columns = engine.Reshape(engine.TensorPermute(x, new[] { 0, 3, 1, 2 }), new[] { n * w, c, h });
        var y = Attend(height, columns);                                                        // [N*W, V, H]
        var rows = engine.Reshape(engine.TensorPermute(engine.Reshape(y, new[] { n, w, v, h }), new[] { 0, 3, 2, 1 }), new[] { n * h, v, w });
        var z = Attend(width, rows);                                                            // [N*H, V, W]
        return engine.TensorPermute(engine.Reshape(z, new[] { n, h, v, w }), new[] { 0, 2, 1, 3 });
    }

    /// <summary>One axial attention over <c>[N, C, L]</c>, returning <c>[N, V, L]</c>.</summary>
    private static Tensor<T> Attend(AxialAttention a, Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        const int heads = KMaXPixelDecoderShape.Heads;
        int n = x.Shape[0], length = x.Shape[2], key = a.KeyDepth, value = a.ValueDepth, dk = key / heads, dv = value / heads, nh = n * heads;
        if (length > KMaXPixelDecoderShape.MaxSpan)
            throw new InvalidOperationException($"kMaX's axial attention covers at most {KMaXPixelDecoderShape.MaxSpan} positions per axis; got {length}.");

        var qkv = Common.KMaXTransformerDecoder.Rows(a.QkvNorm,
            Common.KMaXTransformerDecoder.Rows(a.Qkv, engine.TensorPermute(x, new[] { 0, 2, 1 })));   // [N, L, 2K + V]
        Tensor<T> Heads(int offset, int depth, int perHead) => engine.Reshape(
            engine.TensorPermute(engine.Reshape(engine.TensorSlice(qkv, new[] { 0, 0, offset }, new[] { n, length, depth }),
                new[] { n, length, heads, perHead }), new[] { 0, 2, 1, 3 }), new[] { nh, length, perHead });
        var q = Heads(0, key, dk);
        var k = Heads(key, key, dk);
        var vh = Heads(2 * key, value, dv);

        // Relative positions: entry (l, m) reads row (m - l) + MAX_SPAN - 1 of each table.
        var distance = new int[length * length];
        for (int l = 0; l < length; l++)
            for (int m = 0; m < length; m++)
                distance[l * length + m] = m - l + KMaXPixelDecoderShape.MaxSpan - 1;
        var oneHot = engine.TensorOneHot<T>(new Tensor<int>(new[] { length * length }, new Vector<int>(distance)), KMaXPixelDecoderShape.RelativePositions);
        Tensor<T> Table(DenseLayer<T> table, int depth) => engine.Reshape(table.Forward(oneHot), new[] { length, length, depth }); // [l, m, d]
        var queryRpe = Table(a.QueryRpe, dk);
        var keyRpe = Table(a.KeyRpe, dk);
        var valueRpe = Table(a.ValueRpe, dv);

        var content = engine.TensorMatMul(q, engine.TensorPermute(k, new[] { 0, 2, 1 }));                            // [NH, l, m]
        var queryTerm = engine.TensorPermute(engine.TensorMatMul(engine.TensorPermute(q, new[] { 1, 0, 2 }),
            engine.TensorPermute(queryRpe, new[] { 0, 2, 1 })), new[] { 1, 0, 2 });                                  // [NH, l, m]
        var keyTerm = engine.TensorPermute(engine.TensorMatMul(engine.TensorPermute(k, new[] { 1, 0, 2 }),
            engine.TensorPermute(keyRpe, new[] { 1, 2, 0 })), new[] { 1, 2, 0 });                                    // [NH, l, m]
        Tensor<T> PerHead(Tensor<T> t) => engine.Reshape(t, new[] { n, heads, length, length });
        var similarity = a.SimilarityNorm.Forward(engine.TensorConcatenate(new[] { PerHead(content), PerHead(queryTerm), PerHead(keyTerm) }, 1));
        similarity = engine.ReduceSum(engine.Reshape(similarity, new[] { n, 3, heads, length, length }), new[] { 1 }, false);
        var weights = engine.TensorSoftmax(engine.Reshape(similarity, new[] { nh, length, length }), 2);

        var retrievedContent = engine.TensorMatMul(weights, vh);                                                    // [NH, l, dv]
        var retrievedRpe = engine.TensorPermute(engine.TensorMatMul(engine.TensorPermute(weights, new[] { 1, 0, 2 }), valueRpe),
            new[] { 1, 0, 2 });                                                                                      // [NH, l, dv]
        Tensor<T> Channels(Tensor<T> t) => engine.Reshape(
            engine.TensorPermute(engine.Reshape(t, new[] { n, heads, length, dv }), new[] { 0, 1, 3, 2 }), new[] { n, value, length });
        var retrieved = engine.TensorConcatenate(new[] { Channels(retrievedContent), Channels(retrievedRpe) }, 1);   // [N, 2V, L]
        retrieved = a.OutputNorm.Forward(engine.Reshape(retrieved, new[] { n, 2 * value, length, 1 }));
        return engine.ReduceSum(engine.Reshape(retrieved, new[] { n, 2, value, length }), new[] { 1 }, false);
    }
}
