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

namespace AiDotNet.ComputerVision.Segmentation.Diffusion;

/// <summary>
/// ODISE Segmentation: Panoptic segmentation via diffusion model features.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Diffusion-based panoptic segmentation. Open-vocabulary scene understanding.
///
/// Common use cases:
/// - Diffusion-based panoptic segmentation
/// - Open-vocabulary scene understanding
/// - Text-guided segmentation via diffusion
/// - Novel category segmentation
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Stable Diffusion UNet features for dense prediction
/// - CLIP text encoder for open-vocabulary category matching
/// - Mask generator trained on frozen diffusion features
/// - Joint text-image representation for panoptic labels
/// </para>
/// <para>
/// <b>Reference:</b> Xu et al., "Open-Vocabulary Panoptic Segmentation with Text-to-Image Diffusion Models", CVPR 2023.
/// </para>
/// <para>
/// <b>Architecture:</b> the native model builds the official NVlabs/ODISE network (<c>odise_with_label.py</c>): a frozen
/// Stable Diffusion v1.3 (VAE and U-Net) read at timestep 0 as a feature extractor (VAE encoder blocks 5 and 7, U-Net
/// output blocks 2, 5, 8 and 11, VAE decoder blocks 2 and 5), the implicit captioner (the frozen CLIP ViT-L/14-336 image
/// embedding projected into the U-Net's text context and time embedding through tanh-gated, zero-initialized
/// <c>PositionalLinear</c> layers), one GroupNorm bottleneck block per feature summed per stride (4, 8, 16, 32; 512
/// wide), Mask2Former's MSDeformAttn pixel decoder and 9-layer masked-attention decoder (100 queries), and ODISE's
/// pooled mask embedding classified by cosine similarity against projected CLIP text embeddings of the class names
/// and a learned null embedding. Only the projections, captioner, decoders and heads train (28.1M parameters, the
/// paper's count); the diffusion model and CLIP stay frozen. Given a CLIP text encoder (the <c>textEncoder</c> constructor), the
/// class embeddings are its encodings of <see cref="ODISESegmentationOptions.ClassNames"/>; without one they are a fixed
/// orthogonal set. Differences from the reference: the names are encoded as given rather than through ODISE's prompt
/// templates, the empty
/// prompt's SD text encoding is model state (zeros until set), the backbone reads the image resized to 512x512 rather
/// than by sliding window, the CLIP ensemble at inference is not applied, and only the parts of the U-Net and VAE
/// decoder the taps read are built.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an ODISE model for open-vocabulary panoptic segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 150);
/// var model = new ODISESegmentation&lt;double&gt;(architecture);
/// // Every tunable is set through the options object; these are the defaults (the paper's configuration):
/// var custom = new ODISESegmentation&lt;double&gt;(architecture,
///     options: new ODISESegmentationOptions { NumClasses = 133, NumQueries = 100, ImageSize = 512 });
///
/// // Or load a pre-trained ONNX model
/// var onnxModel = new ODISESegmentation&lt;double&gt;(architecture, "odise_model.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Open-Vocabulary Panoptic Segmentation with Text-to-Image Diffusion Models", "https://arxiv.org/abs/2303.04803", Year = 2023, Authors = "Xu et al.")]
public partial class ODISESegmentation<T> : Common.PanopticSegmentationBase<T>, AiDotNet.Interfaces.ITrainingObjectiveProvider<T>
{
    private readonly ODISESegmentationOptions _options;

    // Only ODISE's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from PanopticSegmentationBase -> SegmentationModelBase.
    // Retained verbatim (including null) so ClonePlanGenerator passes null on default-objective clones rather than
    // NeuralNetworkBase.LossFunction's non-null fallback, keeping UsesSetPredictionLoss true across clones.
    private ILossFunction<T>? _lossFunction;
    /// <summary>Whether Train descends the Mask2Former set-prediction loss (no loss function was given).</summary>
    internal bool UsesSetPredictionLoss => _lossFunction is null;
    // The frozen CLIP text tower that embeds the class names (ODISE's CategoryEmbed); null uses the fixed table.
    private readonly ITextEncoder<T>? _textEncoder;
    private ODISENetwork<T>? _network;
    // The decoders and heads: the network's own, or those built on a supplied backbone (then there is no network).
    private ODISEHeads<T>? _heads;
    // What supplied layers stand for in a derived model that offers the choice; null runs them as the network, unchecked.
    private readonly CustomLayerRole? _customLayerRole;

    // Draws the set-prediction loss's sampled points. The network shares this instance; as the model's own field it is part
    // of the model's state, so a clone or a restored checkpoint continues the stream.
    private Random? _trainingRandom;
    // The network configuration a derived model (panoptic ODISE) fixes; null derives it from the options.
    private readonly ODISEConfiguration? _configuration;
    private HashSet<ILayer<T>>? _frozenLayers;
    private bool _lazyShapesResolved;

    /// <summary>
    /// Gets whether using native mode (trainable) or ONNX mode (inference only).
    /// </summary>
    internal bool UseNativeMode => _useNativeMode;

    /// <summary>The native network, or null for custom layers or ONNX.</summary>
    internal ODISENetwork<T>? Network => _network;

    /// <summary>The native decoders and heads, or null when custom layers are the whole network or for ONNX.</summary>
    internal ODISEHeads<T>? Heads => _heads;

    /// <summary>
    /// ODISE's stuff/thing split: the first third of the class list is "stuff" (amorphous regions
    /// like sky or road), the rest are countable "things". Kept as a static helper so both
    /// constructors can hand the same split to the panoptic base before any field is assigned.
    /// </summary>
    private static int StuffClassCount(int numClasses) => Math.Max(1, numClasses / 3);

    /// <summary>
    /// Initializes ODISESegmentation in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function. When omitted the model trains with the Mask2Former set-prediction
    /// loss ODISE uses.</param>
    /// <param name="options">Optional model options.</param>
    // The shipped optional-argument constructor is kept (binary compatibility) beside the wider text-encoder one.
#pragma warning disable RS0027
    public ODISESegmentation(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        ODISESegmentationOptions? options = null)
        : base(architecture, optimizer,
               Common.IgnoreIndexCrossEntropyLoss<T>.Resolve(lossFunction, (options ??= new ODISESegmentationOptions()).IgnoreIndex, options.NumClasses),
               options.NumClasses, StuffClassCount(options.NumClasses), options.NumClasses - StuffClassCount(options.NumClasses))
    {
        options.Validate();
        _options = options; Options = _options;
        MaxGradNorm = NumOps.FromDouble(options.MaxGradNorm);
        _lossFunction = lossFunction;
        InitializeLayers();
    }
#pragma warning restore RS0027

    /// <summary>
    /// Initializes ODISESegmentation in native (trainable) mode with a CLIP text encoder for the class names, as ODISE
    /// classifies against CLIP's text embeddings of <see cref="ODISESegmentationOptions.ClassNames"/>.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">The frozen CLIP text encoder that embeds the class names.</param>
    /// <param name="optimizer">Gradient-based optimizer (null: AdamW).</param>
    /// <param name="lossFunction">Loss function (null: the Mask2Former set-prediction loss).</param>
    /// <param name="options">Optional model options; <see cref="ODISESegmentationOptions.ClassNames"/> names the classes.</param>
    public ODISESegmentation(NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction,
        ODISESegmentationOptions? options)
        : base(architecture, optimizer,
               Common.IgnoreIndexCrossEntropyLoss<T>.Resolve(lossFunction, (options ??= new ODISESegmentationOptions()).IgnoreIndex, options.NumClasses),
               options.NumClasses, StuffClassCount(options.NumClasses), options.NumClasses - StuffClassCount(options.NumClasses))
    {
        _textEncoder = textEncoder ?? throw new ArgumentNullException(nameof(textEncoder));
        options.Validate();
        _options = options; Options = _options;
        MaxGradNorm = NumOps.FromDouble(options.MaxGradNorm);
        _lossFunction = lossFunction;
        InitializeLayers();
    }

    /// <summary>
    /// Builds the native network of an explicit configuration with a CLIP text encoder: the construction path the
    /// panoptic ODISE shares.
    /// </summary>
    private protected ODISESegmentation(NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction,
        ODISESegmentationOptions options,
        ODISEConfiguration configuration,
        CustomLayerRole customLayerRole)
        : base(architecture, optimizer,
               Common.IgnoreIndexCrossEntropyLoss<T>.Resolve(lossFunction, options.IgnoreIndex, options.NumClasses),
               options.NumClasses, StuffClassCount(options.NumClasses), options.NumClasses - StuffClassCount(options.NumClasses))
    {
        _textEncoder = textEncoder ?? throw new ArgumentNullException(nameof(textEncoder));
        _configuration = configuration ?? throw new ArgumentNullException(nameof(configuration));
        _customLayerRole = customLayerRole;
        options.Validate();
        _options = options; Options = _options;
        MaxGradNorm = NumOps.FromDouble(options.MaxGradNorm);
        _lossFunction = lossFunction;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes ODISESegmentation in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
#pragma warning disable RS0027
    public ODISESegmentation(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ODISESegmentationOptions? options = null)
        : base(architecture, onnxModelPath, (options ??= new ODISESegmentationOptions()).NumClasses,
               StuffClassCount(options.NumClasses), options.NumClasses - StuffClassCount(options.NumClasses))
    {
        options.Validate();
        _options = options; Options = _options;
        InitializeLayers();
    }
#pragma warning restore RS0027

    /// <summary>The network configuration the options describe; the paper's with the default options.</summary>
    /// <param name="o">The options.</param>
    /// <param name="classes">The class count.</param>
    /// <param name="textDim">The class-name embedding width: the text encoder's, or CLIP's joint width without one.</param>
    internal static ODISEConfiguration Configuration(ODISESegmentationOptions o, int classes, int? textDim = null)
    {
        return new ODISEConfiguration
        {
            ImageSize = o.ImageSize,
            VaeBase = o.VaeBaseChannels,
            VaeMultipliers = (int[])o.VaeChannelMultipliers.Clone(),
            UNetBase = o.UNetBaseChannels,
            UNetMultipliers = (int[])o.UNetChannelMultipliers.Clone(),
            UNetHeads = o.UNetAttentionHeads,
            ContextDim = o.ContextDimension,
            Timestep = o.DiffusionTimestep,
            Clip = new ClipVisionConfiguration
            {
                ImageSize = o.ClipImageSize,
                PatchSize = o.ClipPatchSize,
                Hidden = o.ClipHiddenDimension,
                Layers = o.ClipLayers,
                Heads = o.ClipHeads,
                Intermediate = o.ClipIntermediateDimension,
            },
            ClipEmbedDim = o.ClipEmbeddingDimension,
            TextDim = textDim ?? o.ClipEmbeddingDimension,
            ProjectionDim = o.ProjectionDimension,
            Decoder = new Common.Mask2FormerNetworkConfiguration
            {
                // The pixel decoder reads the four ProjectionDimension-wide feature maps of the diffusion backbone (only
                // their widths are read from this; the backbone is ODISE's own).
                Backbone = new Common.MultiScaleBackboneConfiguration
                {
                    Kind = Common.MultiScaleBackboneKind.ConvNeXt,
                    Widths = Enumerable.Repeat(o.ProjectionDimension, 4).ToArray(),
                },
                Dim = o.HiddenDimension,
                Queries = o.NumQueries,
                DecoderLayers = o.DecoderLayers,
                FeedForward = o.DecoderFeedForwardDimension,
                EncoderLayers = o.PixelDecoderLayers,
                EncoderFeedForward = o.PixelDecoderFeedForwardDimension,
                Classes = classes,
                LinearClassHead = false,
            },
        };
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? Forward(input) : PredictOnnx(input);

    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4; if (!hasBatch) input = AddBatchDimension(input);
        Tensor<T> output;
        if (_heads is null)
        {
            output = input;
            foreach (var layer in Layers) output = layer.Forward(output);
        }
        else
        {
            var predictions = _heads.Forward(input);
            output = Common.Mask2FormerNetwork<T>.SemanticInference(Engine, predictions[predictions.Count - 1], input.Shape[2], input.Shape[3]);
        }
        if (!hasBatch) output = RemoveBatchDimension(output);
        return output;
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    /// <remarks>A loss configured after construction replaces the set-prediction objective, as the constructor's does.</remarks>
    private protected override void OnLossFunctionConfigured(ILossFunction<T> lossFunction) => _lossFunction = lossFunction;

    /// <summary>
    /// The default optimizer clips at the options' <c>MaxGradNorm</c>, the norm the network
    /// clips at, so one value governs the step. ODISE's paper (Xu et al. 2023, Sec. 4.1 and Appendix A) states no
    /// gradient clipping and its official code is under a non-commercial licence, so the value stays the library's 1.0.
    /// </summary>
    private protected override double DefaultGradientClipNorm => _options.MaxGradNorm;

    private protected override bool LearningRuleTakesStep(Tensor<T> input, Tensor<T> expected)
        => UsesSetPredictionLoss && _heads is not null;

    /// <summary>Trains with the Mask2Former set-prediction loss when no loss function was given to the constructor.</summary>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
    {
        if (!UsesSetPredictionLoss || _heads is null) return false;
        if (!_useNativeMode) throw new NotSupportedException("Training is not supported in ONNX inference mode.");
        TrainWithCustomObjective(input, expected, SetPredictionLoss, Optimizer);
        return true;
    }

    /// <summary>The set-prediction loss of one training batch (point-sampled, as the reference's criterion).</summary>
    internal Tensor<T> SetPredictionLoss(Tensor<T> input, Tensor<T> expected) => SetPredictionLoss(input, expected, sampled: true);

    /// <summary>
    /// The set-prediction loss of one batch: over 12544 sampled points (training, drawing from the network's training
    /// random source), or over every pixel (<paramref name="sampled"/> false: the deterministic value the sampled loss
    /// estimates, which reads no random source).
    /// </summary>
    private Tensor<T> SetPredictionLoss(Tensor<T> input, Tensor<T> expected, bool sampled)
    {
        var heads = _heads ?? throw new InvalidOperationException("The native network is not initialized.");
        bool hasBatch = input.Rank == 4;
        var batched = hasBatch ? input : AddBatchDimension(input);
        var target = hasBatch ? expected : Engine.Reshape(expected, new[] { 1 }.Concat(expected.Shape.ToArray()).ToArray());
        return Common.Mask2FormerNetwork<T>.SetPredictionLoss(Engine, heads.Forward(batched), target, _numClasses, _options.IgnoreIndex,
            sampled ? heads.Mask2Former.TrainingRandom : null);
    }

    /// <inheritdoc/>
    TrainingObjectiveKind AiDotNet.Interfaces.ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    /// <inheritdoc/>
    Tensor<T> AiDotNet.Interfaces.ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget)
        => proposedTarget;

    /// <summary>
    /// The objective Train descends: the set-prediction loss of the diffusion classifier (the CLIP image branch joins
    /// only at inference, as in NVlabs/ODISE), evaluated over every pixel so the value is deterministic; or the
    /// configured loss when one was given. Without this, the objective read back was the configured fallback loss on
    /// the CLIP-fused prediction, a different function from the one the optimizer minimizes.
    /// </summary>
    T AiDotNet.Interfaces.ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
        => Common.Mask2FormerNetwork<T>.EvaluateTrainingObjective(this,
            UsesSetPredictionLoss && _heads is not null && _useNativeMode
                ? DenseSetPredictionLoss
                : null,
            input, target);

    private Tensor<T> DenseSetPredictionLoss(Tensor<T> input, Tensor<T> expected) => SetPredictionLoss(input, expected, sampled: false);

    /// <summary>ODISE trains only its projections, captioner, decoders and heads; the diffusion model and CLIP stay frozen.</summary>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
    {
        if (_network is null) return parameters;
        var frozen = new HashSet<Tensor<T>>(
            AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(_network.FrozenLayers.Cast<ILayer<T>>().ToList(), -1),
            TensorReferenceComparer<Tensor<T>>.Instance);
        return parameters.Where(parameter => !frozen.Contains(parameter)).ToList();
    }

    /// <inheritdoc />
    protected override AiDotNet.Models.Parameters.ParameterSlotRole ResolveLayerParameterRole(int layerIndex,
        AiDotNet.Models.Parameters.ParameterSlotRole declared)
    {
        if (declared != AiDotNet.Models.Parameters.ParameterSlotRole.Trainable || _network is null) return declared;
        _frozenLayers ??= new HashSet<ILayer<T>>(_network.FrozenLayers);
        return _frozenLayers.Contains(Layers[layerIndex]) ? AiDotNet.Models.Parameters.ParameterSlotRole.Frozen : declared;
    }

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

    /// <summary>Builds the diffusion feature extractor, the implicit captioner, the projections, the decoders and the heads.</summary>
    protected override void InitializeLayers()
    {
        if (_options is null || _heads is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            if (Layers.Count == 0) Layers.AddRange(Architecture.Layers);
            if (_customLayerRole != CustomLayerRole.Backbone)
            {
                _encoderLayerEnd = Architecture.Layers.Count / 2;
                if (_customLayerRole == CustomLayerRole.WholeNetwork) CheckClassScores();
                return;
            }

            _encoderLayerEnd = Architecture.Layers.Count;
        }
        else if (_channels != 3)
        {
            // Stable Diffusion's VAE and CLIP read RGB; supplied layers read whatever they were built for.
            throw new ArgumentException($"ODISE's diffusion backbone reads RGB images, but the architecture has {_channels} input channels.");
        }

        var configuration = _configuration ?? Configuration(_options, _numClasses, _textEncoder?.TextEmbeddingDimension);
        var random = _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42);
        Tensor<T> classes;
        if (_textEncoder is not null)
        {
            // CategoryEmbed: CLIP's (normalized) text embeddings of the class names.
            var names = _options.ClassNames ?? Enumerable.Range(0, _numClasses).Select(i => $"class {i}").ToArray();
            if (names.Length != _numClasses)
                throw new ArgumentException($"ClassNames has {names.Length} names but NumClasses is {_numClasses}.");
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                classes = Common.TextEmbeddingClassifier.EncodeNormalized(_textEncoder, names);
        }
        else
        {
            // Without a text encoder the class embeddings are a fixed orthogonal set (OMG-Seg's fallback).
            var table = Foundation.OMGSegNetwork<T>.FixedClassEmbeddings(_numClasses, configuration.TextDim, random);
            classes = Engine.TensorTranspose(Engine.TensorSlice(table, new[] { 0, 0 }, new[] { configuration.TextDim, _numClasses }));
        }
        var layers = new List<LayerBase<T>>();
        if (Layers.Count > 0)
        {
            var backbone = SuppliedBackbone();
            _heads = new ODISEHeads<T>(Engine, layers, configuration, backbone, classes, random);
            _heads.Initialize();
            Layers.AddRange(layers);
            return;
        }

        _network = new ODISENetwork<T>(Engine, layers, configuration, classes, random);
        _network.Initialize();
        _heads = _network.Heads;
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.Count;
    }

    /// <summary>
    /// Runs the layers on a blank image of the model's size, in evaluation mode: a supplied layer's normalization
    /// statistics must not take it in.
    /// </summary>
    private TResult ProbeLayers<TResult>(Func<Tensor<T>, TResult> run)
    {
        foreach (var layer in Layers) layer.SetTrainingMode(false);
        try
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            using var inference = InferenceMode.Enter();
            return run(new Tensor<T>(new[] { 1, _channels, _height, _width }));
        }
        finally
        {
            foreach (var layer in Layers) layer.SetTrainingMode(IsTrainingMode);
        }
    }

    private void CheckClassScores() => ProbeLayers(image =>
    {
        var output = image;
        foreach (var layer in Layers) output = layer.Forward(output);
        if (output.Rank != 4 || output.Shape[1] != _numClasses)
            throw new ArgumentException(
                $"The architecture's layers are the whole network (CustomLayerRole.WholeNetwork), so they must output class scores [B, {_numClasses}, H, W]; for a {_height}x{_width} image they output [{string.Join(", ", output.Shape.ToArray())}]. "
                + "Use CustomLayerRole.Backbone for layers that produce feature maps.");
        return true;
    });

    /// <summary>Registers the pixel decoder's deformable encoder layers, which are parameter modules rather than layers.</summary>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent("odise-pixel-decoder-encoder", new DelegatingCvParameterModule<T>(EncoderParameterSources));
    }

    private IEnumerable<AiDotNet.Interfaces.IParameterSource<T>?> EncoderParameterSources()
        => _heads is null
            ? Enumerable.Empty<AiDotNet.Interfaces.IParameterSource<T>?>()
            : _heads.Mask2Former.PixelDecoder.EncoderLayers;

    /// <summary>Resolves the lazy layers through one real forward: the network is not a sequential layer chain.</summary>
    protected override void ResolveLazyLayerShapes()
    {
        if (_lazyShapesResolved) return;
        var heads = _heads;
        if (heads is null) { base.ResolveLazyLayerShapes(); return; }
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        ProbeLayers(image => heads.Forward(image));
        _lazyShapesResolved = true;
    }

    /// <summary>The class embeddings are model state: a text encoder's output is not re-derivable without the encoder.</summary>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareDoubleVector("ODISENetwork.ClassEmbeddings",
            () => _heads is null ? null : new Vector<double>(_heads.ClassEmbeddings.Cast<double>().ToArray()),
            value =>
            {
                if (value is null) return;
                // Fitted state: owned storage, never arena scratch.
                using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
                var heads = _heads ?? throw new InvalidOperationException("The saved model has ODISE's decoders but this instance has none.");
                if (value.Length != heads.ClassEmbeddings.Length)
                    throw new InvalidOperationException($"The saved class embeddings hold {value.Length} values; this network needs {heads.ClassEmbeddings.Length}.");
                heads.ClassEmbeddings = new Tensor<double>(value.ToArray(), heads.ClassEmbeddings.Shape.ToArray()).Cast<T>();
            });
        // SD's empty-prompt encoding is a constant of the released text encoder, not derivable from the layers.
        state.DeclareDoubleVector("ODISENetwork.UnconditionalContext",
            () => _network is null ? null : new Vector<double>(_network.UnconditionalContext.Cast<double>().ToArray()),
            value =>
            {
                if (value is null) return;
                using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
                var network = _network ?? throw new InvalidOperationException("The saved model has a native ODISE network but this instance has none.");
                if (value.Length != network.UnconditionalContext.Length)
                    throw new InvalidOperationException($"The saved unconditional context holds {value.Length} values; this network needs {network.UnconditionalContext.Length}.");
                network.UnconditionalContext = new Tensor<double>(value.ToArray(), network.UnconditionalContext.Shape.ToArray()).Cast<T>();
            });
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => _heads is null ? base.GetNamedLayerActivations(input) : ObservedLayerActivations(input.Rank == 4 ? input : AddBatchDimension(input));

    /// <summary>
    /// Collects metadata describing this model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "ODISESegmentation" }, { "SegmentationType", "Panoptic" }, { "InputHeight", _height },
            { "InputWidth", _width }, { "NumClasses", _numClasses }, { "NumQueries", _options.NumQueries },
            { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count }
        },
        ModelDataProvider = () => SerializeForMetadata()
    };

    /// <inheritdoc />
    public override PanopticSegmentationResult<T> SegmentPanoptic(Tensor<T> image)
        => SegmentPanopticFromSemanticPrediction(image);
}
