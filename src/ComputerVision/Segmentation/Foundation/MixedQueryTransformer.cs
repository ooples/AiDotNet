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

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// MixedQueryTransformer (MQ-Former): Dynamic Query Melding for Multi-Dataset Segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> MixedQueryTransformer scales mask-based segmentation across multiple diverse datasets
/// by dynamically melding (fusing) instance queries and stuff queries through cross-attention. This
/// allows the model to generalize well across different segmentation benchmarks without dataset-specific
/// fine-tuning.
///
/// Common use cases:
/// - Multi-dataset panoptic segmentation
/// - Cross-domain segmentation transfer
/// - Production systems trained on diverse data sources
/// - Research in universal segmentation scaling
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Dynamic query melding: instance and stuff queries interact via cross-attention layers
/// - Multi-dataset training with unified query representations
/// - Backbone: ResNet-50 or Swin-L transformer
/// - Built on Mask2Former architecture with query interaction extensions
/// </para>
/// <para>
/// <b>Reference:</b> "MixedQueryTransformer: Dynamic Query Melding for Multi-Dataset Segmentation", CVPR 2025.
/// </para>
/// <para>
/// <b>Implementation status:</b> the native layers are MQ-Former's architecture (Wang et al. 2024, Sec. 3-4, whose
/// hyperparameters follow Mask DINO): a Swin-B image encoder by default (Swin-L or ResNet-50 selectable); a segmentation
/// encoder that is Mask DINO's 6-layer multi-scale deformable encoder with a stride-4 FPN; and a decoder over mixed
/// queries, 300 conditional queries selected from the encoder's highest-scoring region proposals plus 100 learnable
/// queries, refined with their boxes by 9 deformable decoder layers that predict class, box and dot-product mask. The
/// paper scores classes against CLIP text embeddings of the label names; this library has no CLIP text tower in this
/// model, so the class head is a linear layer over <c>NumClasses</c>. The synthetic mask/caption augmentation is a
/// training-data method and is not part of the model.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a MixedQueryTransformer model for multi-dataset panoptic segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 133);
/// var model = new MixedQueryTransformer&lt;double&gt;(architecture, options: new MixedQueryTransformerOptions { NumClasses = 133 });
///
/// // Or load a pre-trained ONNX model for cross-dataset segmentation
/// var onnxModel = new MixedQueryTransformer&lt;double&gt;(architecture, "querymeldnet.onnx", options: new MixedQueryTransformerOptions { NumClasses = 133 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ResearchPaper("Mixed-Query Transformer: A Unified Image Segmentation Architecture",
    "https://arxiv.org/abs/2404.04469",
    Year = 2024,
    Authors = "Pei Wang, Zhaowei Cai, Hao Yang, Ashwin Swaminathan, R. Manmatha, Stefano Soatto")]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PaperOptimizer(OptimizerKind.AdamW, WeightDecay = 0.05, WarmupSteps = 10,
                DecayRate = 0.1, MilestoneFractions = [0.9, 0.95],
                Schedule = LearningRateSchedulerType.MultiStep,
                Source = "Xu et al. 2024, Sec. 4: AdamW with a weight decay of 0.05, 10 warmup "
                        + "iterations, and the learning rate decayed at 0.9 and 0.95 of training. No "
                        + "single learning rate is declared because the paper gives a base rate of 2e-4 "
                        + "for the segmentation encoder and decoder and 2e-5 for the backbone, and this "
                        + "model builds one optimizer over both. The decay factor is not stated, so the "
                        + "library default of 0.1 applies and is declared explicitly.")]
public partial class MixedQueryTransformer<T> : Common.PanopticSegmentationBase<T>
{
    private readonly MixedQueryTransformerOptions _options;

    #region Fields

    // Only MixedQueryTransformer's OWN configuration lives here. _height, _width, _channels,
    // _numClasses, _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and
    // _encoderLayerEnd all come from PanopticSegmentationBase -> SegmentationModelBase.
    private readonly int _numQueries;
    private readonly MixedQueryTransformerModelSize _modelSize;
    // The paper's backbone, deformable pixel decoder and query decoder, held in Layers in that order.
    private readonly Common.MaskQueryArchitecture<T> _architecture;
    private bool _ownBackbone = true;
    private bool _lazyShapesResolved;

    #endregion

    #region Properties

    // SupportsTraining, NumClasses, InputHeight, InputWidth and IsOnnxMode are inherited from
    // SegmentationModelBase and say exactly the same thing.
    internal bool UseNativeMode => _useNativeMode;
    internal MixedQueryTransformerModelSize ModelSize => _modelSize;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes MixedQueryTransformer in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function (default: CrossEntropyLoss).</param>
    /// <param name="numClasses">Number of output classes (default: 133 for COCO panoptic).</param>
    /// <param name="numQueries">Number of melded queries (default: 200).</param>
    /// <param name="modelSize">Backbone size (default: R50).</param>
    /// <param name="dropRate">Dropout rate (default: 0.1).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable MixedQueryTransformer. The 200 queries are split between
    /// instance queries (for countable objects) and stuff queries (for uncountable regions like sky),
    /// and then melded via cross-attention for improved multi-dataset performance.
    /// </para>
    /// </remarks>
    public MixedQueryTransformer(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        MixedQueryTransformerOptions? options = null)
        : this(options ?? new MixedQueryTransformerOptions(), architecture, optimizer, lossFunction)
    {
    }

    private MixedQueryTransformer(
        MixedQueryTransformerOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction)

        // The base resolves height/width/channels/options.NumClasses/native-mode from the architecture, and
        // defaults `optimizer` LAZILY via CreateDefaultOptimizer() - which is why null is passed
        // straight through instead of `optimizer ?? new AdamWOptimizer<...>(this)`, an expression
        // that cannot appear in a constructor initializer.
        : base(architecture, optimizer, Common.IgnoreIndexCrossEntropyLoss<T>.Resolve(lossFunction, options.IgnoreIndex, options.NumClasses), options.NumClasses,
               Math.Max(1, options.NumClasses / 3), options.NumClasses - Math.Max(1, options.NumClasses / 3))
    {
        options.Validate();
        _options = options;
        Options = _options;
        _numQueries = options.NumQueries;
        _modelSize = options.ModelSize;

        _architecture = CreateArchitecture(options, _height, _width);
        InitializeLayers();
    }

    /// <inheritdoc />
    /// <remarks>
    /// THE PAPER'S RATE, NOT THE LIBRARY DEFAULT. Constructed with no options this trained at
    /// InitialLearningRate = 1e-3, ten times the published rate and unreachable by a caller.
    /// <para>
    /// This lives in the hook rather than in the constructor because the base builds the optimizer
    /// LAZILY - assigning the field directly in the constructor is what the re-parenting removed, and
    /// re-adding it here would have been overwritten the first time the base resolved its own. The
    /// rate itself is preserved exactly; only where it is applied has moved.
    /// </para>
    /// </remarks>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
        => PaperOptimizerFactory.VerifyHandBuilt(this,
             new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                }));

    /// <summary>
    /// Initializes MixedQueryTransformer in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="numClasses">Number of output classes (default: 133).</param>
    /// <param name="numQueries">Number of melded queries (default: 200).</param>
    /// <param name="modelSize">Backbone size for metadata (default: R50).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained MixedQueryTransformer from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public MixedQueryTransformer(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        MixedQueryTransformerOptions? options = null)
        : this(options ?? new MixedQueryTransformerOptions(), architecture, onnxModelPath)
    {
    }

    private MixedQueryTransformer(
        MixedQueryTransformerOptions options,
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath)

        // The base's ONNX constructor already validates the path, sets ONNX mode, resolves the input
        // geometry and opens the InferenceSession - the same twenty lines this used to repeat.
        : base(architecture, onnxModelPath, options.NumClasses,
               Math.Max(1, options.NumClasses / 3), options.NumClasses - Math.Max(1, options.NumClasses / 3))
    {
        options.Validate();
        _options = options;
        Options = _options;
        _numQueries = options.NumQueries;
        _modelSize = options.ModelSize;

        _architecture = CreateArchitecture(options, _height, _width);

        InitializeLayers();
    }

    #endregion

    #region Public Methods

    /// <summary>
    /// Runs a forward pass through MixedQueryTransformer for multi-dataset segmentation.
    /// </summary>
    /// <param name="input">The input image tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>Per-pixel segmentation logits tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pass an image to get segmentation predictions with melded queries.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? Forward(input) : PredictOnnx(input);
    }

    #endregion

    #region Private Methods

    /// <summary>
    /// MQ-Former's architecture for <paramref name="options"/>: the Swin-B (default), Swin-L or R50 image encoder, the
    /// Mask DINO-style segmentation encoder and the mixed-query decoder (300 conditional queries selected from the
    /// encoder's proposals plus 100 learnable queries).
    /// </summary>
    internal static Common.MaskQueryArchitecture<T> CreateArchitecture(MixedQueryTransformerOptions options, int height, int width)
    {
        var settings = options.Architecture ?? throw new ArgumentException("Architecture must be set.", nameof(options));
        if (options.NumLearnableQueries < 0) throw new ArgumentException("NumLearnableQueries must not be negative.", nameof(options));
        var backbone = settings.BackboneShape(options.ModelSize switch
        {
            MixedQueryTransformerModelSize.SwinBase => Common.QueryBackboneShape.SwinBase(height, width),
            MixedQueryTransformerModelSize.SwinLarge => Common.QueryBackboneShape.SwinLarge(height, width),
            _ => Common.QueryBackboneShape.ResNet50(),
        });
        var decoder = new Common.MaskQueryDecoderShape(settings.HiddenDimension, settings.DecoderFeedForwardDimension,
            settings.NumHeads, settings.DecoderLayers, options.NumClasses, settings.MaskDimension,
            learnableQueries: options.NumLearnableQueries, selectedQueries: options.NumQueries, points: settings.NumSamplingPoints);
        return new Common.MaskQueryArchitecture<T>(backbone, settings.PixelDecoderShape(), decoder,
            Common.MaskQueryDecoderKind.Deformable, options.NumClasses);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Backbone, deformable pixel decoder and query decoder, then MaskFormer semantic inference on the last decoder
    /// layer's prediction: per-class log scores <c>[B, K, H, W]</c> at the input size.
    /// </remarks>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var (predictions, _) = _architecture.Decode(Layers, _encoderLayerEnd, _ownBackbone, input);
        var scores = _architecture.SemanticScores(predictions[predictions.Count - 1], input.Shape[2], input.Shape[3]);
        if (!hasBatch) scores = RemoveBatchDimension(scores);
        return scores;
    }

    /// <summary>
    /// The training forward: the same semantic scores <see cref="Forward"/> returns (the layers are not a sequential
    /// chain, so the base layer walk would train a different tensor). The layer seeds are wired first, as the base does.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        EnsureLayerRandomSeedsWired();
        return Forward(input);
    }

    /// <summary>
    /// Resolves the lazy layers through the real multi-scale forward: the pixel and query decoders read backbone
    /// stages and each other, not their sequential predecessors, so the base's sequential shape walk would size them
    /// wrongly. Every layer here sizes its weights by channel count, so a ResNet backbone is probed at 64x64.
    /// </summary>
    protected override void ResolveLazyLayerShapes()
    {
        if (_lazyShapesResolved || Layers is null || Layers.Count == 0) return;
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
                bool fixedSize = !_ownBackbone || _architecture.Backbone.Kind == Common.QueryBackboneKind.Swin;
                int probeHeight = fixedSize || _height <= 64 ? _height : 64;
                int probeWidth = fixedSize || _width <= 64 ? _width : 64;
                Forward(new Tensor<T>([1, _channels, probeHeight, probeWidth]));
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

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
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

    // AddBatchDimension and RemoveBatchDimension come from SegmentationModelBase.

    #endregion

    #region Abstract Implementation

    /// <summary>
    /// Initializes the encoder and decoder layers for MixedQueryTransformer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In native mode, builds the backbone encoder and query-meld decoder.
    /// In ONNX mode, no layers are created.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) { ClearLayers(); return; }
        _ownBackbone = Architecture.Layers is not { Count: > 0 };
        if (!_ownBackbone)
        {
            // Caller-supplied layers act as the backbone; they must produce the four stride-4..32 stages.
            Layers.AddRange(Architecture.Layers!);
            _encoderLayerEnd = Architecture.Layers!.Count;
        }
        else
        {
            var backbone = _architecture.CreateBackboneLayers(_channels).ToList();
            _encoderLayerEnd = backbone.Count;
            Layers.AddRange(backbone);
        }

        Layers.AddRange(_architecture.CreateHeadLayers());
    }

    // UpdateParameters folded one enumeration the base already folds. Removed under AIDN082.
    /// <summary>
    /// Collects metadata describing this MixedQueryTransformer model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns a summary for saving or display.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "MixedQueryTransformer" }, { "InputHeight", _height }, { "InputWidth", _width },
                { "InputChannels", _channels }, { "NumClasses", _numClasses },
                { "NumQueries", _numQueries }, { "ModelSize", _modelSize.ToString() },
                { "DecoderDim", _architecture.Decoder.HiddenDim }, { "UseNativeMode", _useNativeMode },
                { "NumLayers", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    // Dispose is inherited: SegmentationModelBase already disposes _onnxSession and sets _disposed,
    // and MixedQueryTransformer owns no further unmanaged resources.

    #endregion

    #region IPanopticSegmentation Implementation

    // NumClasses, InputHeight, InputWidth, IsOnnxMode, Segment, NumStuffClasses and NumThingClasses
    // are all supplied by SegmentationModelBase / PanopticSegmentationBase.

    /// <inheritdoc/>
    public override PanopticSegmentationResult<T> SegmentPanoptic(Tensor<T> image)
        => SegmentPanopticFromSemanticPrediction(image);

    #endregion
}
