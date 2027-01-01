using AiDotNet.Interfaces;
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
/// X-Decoder: Generalized Decoding for Pixel, Image, and Language.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> X-Decoder is a generalist model that simultaneously handles referring
/// segmentation (find and segment an object from a text description), open-vocabulary segmentation
/// (segment objects from any text class list), and image captioning — all with one shared decoder.
/// It bridges the gap between pixel-level understanding and language understanding.
///
/// Common use cases:
/// - Referring segmentation ("segment the red car on the left")
/// - Open-vocabulary semantic segmentation with arbitrary class names
/// - Image captioning and visual question answering
/// - Multi-modal vision-language systems
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Two-path decoder: pixel path (mask predictions) and token path (text predictions)
/// - Both paths share the same cross-attention mechanism
/// - Supports any combination of text, pixel, and image inputs/outputs
/// - Backbone: Focal-T/B/L transformer
/// - Single model handles 7+ vision-language tasks
/// </para>
/// <para>
/// <b>Reference:</b> Zou et al., "Generalized Decoding for Pixel, Image, and Language", CVPR 2023.
/// </para>
/// <para>
/// <b>Implementation:</b> the native network follows microsoft/X-Decoder (<c>configs/xdecoder/segvlp_focalt_lang.yaml</c>):
/// a multi-scale backbone; MaskFormer's <c>transformer_encoder_fpn</c> pixel decoder (6 post-norm transformer encoder
/// layers on res5, a GroupNorm FPN over res4..res2, 512 channels, 3x3 mask-feature convolution); the shared
/// Mask2Former masked-attention decoder (9 layers, 101 queries: 100 object queries and the grounding/caption query,
/// hidden 512, FFN 2048, 8 heads, 3-layer mask MLP); and X-Decoder's text-space classifier
/// (<c>class_embed</c>, a bias-free 512 x 512 projection, cosine similarity to the class embeddings times
/// <c>exp(logit_scale)</c>, a "background" embedding as the no-object class). Given a text encoder (the
/// <c>textEncoder</c> constructor), the class embeddings are its normalized embeddings of
/// <c>"a photo of a {name}."</c> for each of <see cref="XDecoderOptions.ClassNames"/> (with the reference's
/// <c>-other</c>/<c>-merged</c>/<c>-stuff</c> suffixes stripped) plus <c>"A background in coco."</c>, and the text space
/// is the encoder's width; they are model state, kept through save/restore and clones. Deviations: Tiny's backbone is the
/// official FocalNet-T, Large's the official FocalNet-L (<c>focall_unicl_lang.yaml</c>) and Base's the official DaViT-d3
/// (<c>davitd3_unicl_lang.yaml</c>, <c>modeling/vision/backbone/davit.py</c>), for which no official X-Decoder Base
/// checkpoint was released; the reference's evaluation averages each class over its 80-template ImageNet prompt
/// ensemble (and samples one template per class in training), while this encodes the single CLIP prompt above; X-Decoder's
/// own 12-layer language encoder and the captioning path are not built (any CLIP-style <see cref="AiDotNet.VisionLanguage.Interfaces.ITextEncoder{T}"/>
/// supplies the text embeddings); without an encoder the class embeddings are a fixed orthonormal set; and training uses
/// the Mask2Former set-prediction loss on semantic targets.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an X-Decoder model for vision-language segmentation and captioning
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.ImageSegmentation,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 150);
/// var model = new XDecoder&lt;double&gt;(architecture, options: new XDecoderOptions { NumClasses = 150 });
///
/// // Or load a pre-trained ONNX model for referring and open-vocabulary segmentation
/// var onnxModel = new XDecoder&lt;double&gt;(architecture, "xdecoder.onnx", options: new XDecoderOptions { NumClasses = 150 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Generalized Decoding for Pixel, Image, and Language", "https://arxiv.org/abs/2212.11270", Year = 2023, Authors = "Zou et al.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4,
                Phase = TrainingPhase.PreTraining,
                Source = "Zou et al. 2023: AdamW in pretraining with an initial learning rate of 1e-4.")]
public partial class XDecoder<T> : Common.PanopticSegmentationBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly XDecoderOptions _options;

    // Only X-Decoder's OWN configuration. _height, _width, _channels, _numClasses, _useNativeMode,
    // _onnxModelPath, _onnxSession, _optimizer, _disposed, _encoderLayerEnd and _numStuffClasses all
    // come from PanopticSegmentationBase -> SegmentationModelBase.
    // The caller's loss argument, kept verbatim (including null) so the clone plan replays null rather than
    // NeuralNetworkBase.LossFunction's resolved default: a clone then still trains the set-prediction loss.
    private ILossFunction<T>? _lossFunction;
    // The frozen text encoder that embeds the class names (X-Decoder's lang_encoder); null uses the fixed table.
    // Retained so the clone plan replays the text-encoder constructor.
    private readonly AiDotNet.VisionLanguage.Interfaces.ITextEncoder<T>? _textEncoder;
    private XDecoderNetwork<T>? _network;
    private bool _lazyShapesResolved;

    internal bool UseNativeMode => _useNativeMode;
    internal XDecoderModelSize ModelSize => _options.ModelSize;

    /// <summary>The native network, or null for custom layers or ONNX.</summary>
    internal XDecoderNetwork<T>? Network => _network;

    /// <summary>
    /// The stuff-class split, computed before construction so it can be handed to the base initializer.
    /// </summary>
    private static int StuffClassCount(int numClasses, XDecoderOptions? options)
        => options?.NumStuffClasses ?? Math.Max(1, numClasses / 3);

    /// <summary>
    /// Initializes X-Decoder in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW as in the paper).</param>
    /// <param name="lossFunction">Loss function. When omitted the model trains with the Mask2Former set-prediction loss
    /// X-Decoder uses for segmentation.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable X-Decoder: a backbone, a pixel decoder and a query decoder whose
    /// queries each predict a mask and a class.
    /// </para>
    /// </remarks>
    // The shipped optional-argument constructor is kept (binary compatibility) beside the wider text-encoder one.
#pragma warning disable RS0027
    public XDecoder(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        XDecoderOptions? options = null)
        : this(options ?? new XDecoderOptions(), architecture, null, optimizer, lossFunction)
    {
    }
#pragma warning restore RS0027

    /// <summary>
    /// Initializes X-Decoder in native (trainable) mode with a text encoder for the class names: X-Decoder classifies
    /// against its language encoder's embeddings of <see cref="XDecoderOptions.ClassNames"/> and a "background" text.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">The frozen text encoder that embeds the class names; its width is the text space.</param>
    /// <param name="optimizer">Gradient-based optimizer (null: AdamW as in the paper).</param>
    /// <param name="lossFunction">Loss function (null: the Mask2Former set-prediction loss).</param>
    /// <param name="options">Optional model options; <see cref="XDecoderOptions.ClassNames"/> names the classes.</param>
    public XDecoder(
        NeuralNetworkArchitecture<T> architecture,
        AiDotNet.VisionLanguage.Interfaces.ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction,
        XDecoderOptions? options)
        : this(options ?? new XDecoderOptions(), architecture,
               textEncoder ?? throw new ArgumentNullException(nameof(textEncoder)), optimizer, lossFunction)
    {
    }

    private XDecoder(
        XDecoderOptions options,
        NeuralNetworkArchitecture<T> architecture,
        AiDotNet.VisionLanguage.Interfaces.ITextEncoder<T>? textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction)
        : base(architecture, optimizer, Common.IgnoreIndexCrossEntropyLoss<T>.Resolve(lossFunction, options.IgnoreIndex, options.NumClasses) ?? new CrossEntropyWithLogitsLoss<T>(), options.NumClasses,
               StuffClassCount(options.NumClasses, options),
               options.NumClasses - StuffClassCount(options.NumClasses, options))
    {
        options.Validate();
        _options = options;
        Options = _options;
        _lossFunction = lossFunction;
        _textEncoder = textEncoder;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes X-Decoder in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
#pragma warning disable RS0027
    public XDecoder(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        XDecoderOptions? options = null)
        : this(options ?? new XDecoderOptions(), architecture, onnxModelPath)
    {
    }
#pragma warning restore RS0027

    private XDecoder(
        XDecoderOptions options,
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath)
        : base(architecture, onnxModelPath, options.NumClasses,
               StuffClassCount(options.NumClasses, options),
               options.NumClasses - StuffClassCount(options.NumClasses, options))
    {
        options.Validate();
        _options = options;
        Options = _options;
        InitializeLayers();
    }

    /// <summary>
    /// The paper configuration (<c>segvlp_focalt_lang.yaml</c>): Tiny is the official FocalNet-T (<c>focal_dw</c>, 96,
    /// depths 2-2-6-2, focal levels and windows 3, overlapped convolutional embedding, post-norm, layer scale, scaling
    /// modulator) on the shared FocalNet; Large is the official FocalNet-L (<c>focall_unicl_lang.yaml</c>, the released
    /// <c>xdecoder_focall_last.pt</c>: <c>focal</c>, 192, depths 2-2-18-2, focal levels 4, windows 3, the same embedding,
    /// post-norm, layer scale and modulator) on the shared FocalNet; Base is the official DaViT-d3 of microsoft/X-Decoder
    /// v2.0's <c>configs/xdecoder/davitd3_unicl_lang.yaml</c> (<c>modeling/vision/backbone/davit.py</c>: patch kernels
    /// 7/2/2/2, strides 4/2/2/2, widths 128/256/512/1024, depths 1/1/9/1, heads and groups 4/8/16/32, window 7) on the
    /// shared DaViT blocks, an architecture-only configuration since no official X-Decoder Base checkpoint was released;
    /// the 512-wide pixel decoder and decoder; 101 queries; a 512-wide text space. Every backbone's
    /// stochastic depth is <paramref name="dropPath"/> (<c>DROP_PATH_RATE</c> 0.3, <see cref="XDecoderOptions.DropRate"/>).
    /// </summary>
    internal static XDecoderConfiguration PaperConfiguration(XDecoderModelSize size, int classes, int queries,
        int height, int width, int channels = 3, double dropPath = 0.3)
    {
        var davit = new Common.DaViTConfiguration { InputChannels = channels, DropPathRate = dropPath };
        var backbone = size switch
        {
            XDecoderModelSize.Base => new Common.MultiScaleBackboneConfiguration
            {
                Kind = Common.MultiScaleBackboneKind.DaViT,
                DaViTConfiguration = davit,
                InputChannels = channels,
                ImageHeight = height,
                ImageWidth = width,
                Depths = davit.Depths,
                Widths = davit.EmbedDims,
            },
            XDecoderModelSize.Large => Common.MultiScaleBackboneConfiguration.Focal(Common.FocalNetConfiguration.Large() with { InputChannels = channels, DropPathRate = dropPath }),
            _ => Common.MultiScaleBackboneConfiguration.Focal(Common.FocalNetConfiguration.SeemTiny() with { InputChannels = channels, DropPathRate = dropPath }),
        };
        return new XDecoderConfiguration { Backbone = backbone, Classes = classes, Queries = queries };
    }

    private XDecoderConfiguration Configuration()
    {
        var configuration = _options.ArchitectureOverride
            ?? PaperConfiguration(_options.ModelSize, _numClasses, _options.NumQueries, _height, _width, _channels, _options.DropRate);
        if (_options.ArchitectureScale is { } scale) configuration = configuration.Scaled(scale);
        // A supplied text encoder fixes the text space's width; otherwise the configuration's (512, or its override's).
        return configuration with
        {
            Classes = _numClasses,
            Queries = _options.NumQueries,
            TextDim = _textEncoder?.TextEmbeddingDimension ?? configuration.TextDim
        };
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? Forward(input) : PredictOnnx(input);
    }

    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        if (input.Rank != 3 && input.Rank != 4)
            throw new ArgumentException("Input must be rank 3 [C,H,W] or rank 4 [N,C,H,W].", nameof(input));
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        Tensor<T> output;
        if (_network is null)
        {
            output = input;
            foreach (var layer in Layers) output = layer.Forward(output);
        }
        else
        {
            var predictions = _network.Forward(input);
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

    /// <summary>Trains with the Mask2Former set-prediction loss when no loss function was given to the constructor.</summary>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
    {
        if (!TrainsSetPredictionLoss) return false;
        if (!_useNativeMode) throw new NotSupportedException("Training is not supported in ONNX inference mode.");
        TrainWithCustomObjective(input, expected, SetPredictionLoss, Optimizer);
        return true;
    }

    /// <summary>Whether Train runs the set-prediction loss (no loss function was given and the native network exists)
    /// rather than the standard step on the configured loss.</summary>
    private bool TrainsSetPredictionLoss => _lossFunction is null && _network is not null;

    /// <summary>The model trains a supervised objective: the set-prediction loss against the semantic target.</summary>
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    /// <inheritdoc/>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <summary>The objective Train descends: the set-prediction loss, or the standard objective of the loss function
    /// given to the constructor.</summary>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
        => Common.Mask2FormerNetwork<T>.EvaluateTrainingObjective(this, TrainsSetPredictionLoss ? SetPredictionLoss : null, input, target);

    /// <summary>The set-prediction loss of one training batch.</summary>
    internal Tensor<T> SetPredictionLoss(Tensor<T> input, Tensor<T> expected)
    {
        var network = _network ?? throw new InvalidOperationException("The native network is not initialized.");
        bool hasBatch = input.Rank == 4;
        var batched = hasBatch ? input : AddBatchDimension(input);
        var target = hasBatch ? expected : Engine.Reshape(expected, new[] { 1 }.Concat(expected.Shape.ToArray()).ToArray());
        return Common.Mask2FormerNetwork<T>.SetPredictionLoss(Engine, network.Forward(batched), target, _numClasses, _options.IgnoreIndex,
            network.TrainingRandom);
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        if (input.Rank != 3 && input.Rank != 4)
            throw new ArgumentException("Input must be rank 3 [C,H,W] or rank 4 [N,C,H,W].", nameof(input));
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

    /// <summary>Builds the backbone, the pixel decoder, the transformer decoder and the text-space classifier.</summary>
    protected override void InitializeLayers()
    {
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        Common.IMultiScaleBackbone<T>? supplied = null;
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            bool backbone = SuppliesBackbone(_options.CustomLayerRole);
            if (Layers.Count > 0) return;
            var enc = _options.EncoderLayerCount;
            if (!backbone && enc is int encVal && (encVal <= 0 || encVal >= Architecture.Layers.Count))
                throw new ArgumentOutOfRangeException(nameof(_options.EncoderLayerCount),
                    $"EncoderLayerCount must be between 1 and {Architecture.Layers.Count - 1}.");
            Layers.AddRange(Architecture.Layers);
            if (!backbone)
            {
                _encoderLayerEnd = enc ?? Architecture.Layers.Count / 2;
                return;
            }

            supplied = SuppliedBackbone();
        }

        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var configuration = Configuration();
        var random = Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42);
        // lang_encoder.get_text_embeddings(class_names + ["background"]): the encoder's embeddings of the prompted names
        // and of the background text, or the fixed table without an encoder.
        var classEmbeddings = Common.TextEmbeddingClassifier.ClassEmbeddingColumns(_textEncoder, _options.ClassNames,
            configuration.Classes, XDecoderNetwork<T>.PromptTemplate, XDecoderNetwork<T>.BackgroundText, configuration.TextDim, random,
            stripDatasetSuffixes: true);
        var layers = new List<LayerBase<T>>();
        _network = new XDecoderNetwork<T>(Engine, layers, configuration, random, classEmbeddings, supplied);
        Layers.AddRange(layers);
        _encoderLayerEnd = Layers.Count;
    }

    /// <summary>Resolves the lazy layers through one real forward: the network is not a sequential layer chain.</summary>
    protected override void ResolveLazyLayerShapes()
    {
        if (_lazyShapesResolved) return;
        if (_network is null) { base.ResolveLazyLayerShapes(); return; }
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using (InferenceMode.Enter())
        {
            _network.Forward(new Tensor<T>(new[] { 1, _channels, _height, _width }));
        }
        _lazyShapesResolved = true;
    }

    /// <summary>The class embeddings are model state: a text encoder's output is not re-derivable without the encoder.</summary>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        Common.TextSpaceClassifierHead<T>.DeclareState(state, "XDecoderNetwork.ClassEmbeddings", () => _network?.Classifier);
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => _network is null ? base.GetNamedLayerActivations(input) : ObservedLayerActivations(input.Rank == 4 ? input : AddBatchDimension(input));

    /// <summary>
    /// Collects metadata describing this X-Decoder model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "XDecoder" }, { "InputHeight", _height }, { "InputWidth", _width },
                { "InputChannels", _channels }, { "NumClasses", _numClasses },
                { "NumQueries", _options.NumQueries }, { "ModelSize", _options.ModelSize.ToString() },
                { "DecoderDim", _network?.Configuration.Hidden ?? 512 }, { "UseNativeMode", _useNativeMode },
                { "NumLayers", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <summary>
    /// Releases managed resources including the ONNX inference session.
    /// </summary>
    /// <param name="disposing">True when called from Dispose().</param>
    protected override void Dispose(bool disposing)
    {
        if (!_disposed)
        {
            if (disposing) { _onnxSession?.Dispose(); _onnxSession = null; }
            _disposed = true;
        }
        base.Dispose(disposing);
    }

    /// <inheritdoc />
    public override PanopticSegmentationResult<T> SegmentPanoptic(Tensor<T> image)
        => SegmentPanopticFromSemanticPrediction(image);
}

/// <summary>
/// X-Decoder's configuration (<c>segvlp_focalt_lang.yaml</c>): the backbone, MaskFormer's
/// <c>TransformerEncoderPixelDecoder</c> (<c>CONVS_DIM</c>, <c>MASK_DIM</c> 512, GroupNorm, 6 encoder layers), the decoder
/// (<c>HIDDEN_DIM</c> 512, 101 queries, 8 heads, FFN 2048, <c>DEC_LAYERS</c> 10 = 9 layers) and the 512-wide text
/// space (<c>DIM_PROJ</c>), plus the language encoder's size for the paper count.
/// </summary>
internal sealed record XDecoderConfiguration
{
    public Common.MultiScaleBackboneConfiguration Backbone { get; init; } = new();

    /// <summary>The pixel decoder's, mask features' and decoder's width (X-Decoder keeps them equal, so the decoder has no
    /// input projections).</summary>
    public int Hidden { get; init; } = 512;

    public int EncoderLayers { get; init; } = 6;

    public int EncoderHeads { get; init; } = 8;

    public int EncoderFeedForward { get; init; } = 2048;

    public int Heads { get; init; } = 8;

    public int FeedForward { get; init; } = 2048;

    public int DecoderLayers { get; init; } = 9;

    /// <summary>All queries: the object queries and, last, the grounding/caption query.</summary>
    public int Queries { get; init; } = 101;

    public int Classes { get; init; } = 133;

    /// <summary>The text space the classifier compares in (<c>DIM_PROJ</c>).</summary>
    public int TextDim { get; init; } = 512;

    /// <summary>The language encoder (not built): <c>transformer</c>, 12 layers, width 512, 77 tokens, CLIP's BPE.</summary>
    public int TextLayers { get; init; } = 12;

    public int TextWidth { get; init; } = 512;

    public int TextContext { get; init; } = 77;

    public int Vocabulary { get; init; } = 49408;

    public const int Levels = 3;

    public int Groups => Gcd(32, Hidden);

    /// <summary>
    /// This configuration reduced by <paramref name="scale"/> (tests): the backbone, the hidden, feed-forward and text-space
    /// widths narrow, the encoder and decoder layer counts shorten, and the head counts, queries and classes stay.
    /// </summary>
    public XDecoderConfiguration Scaled(Common.ArchitectureScale scale) => this with
    {
        Backbone = Backbone.Scaled(scale),
        Hidden = scale.Narrow(Hidden),
        EncoderFeedForward = scale.Narrow(EncoderFeedForward),
        FeedForward = scale.Narrow(FeedForward),
        TextDim = scale.Narrow(TextDim),
        EncoderLayers = scale.Shallow(EncoderLayers),
        DecoderLayers = scale.Shallow(DecoderLayers),
    };

    public Common.Mask2FormerDecoderSpec DecoderSpec
        => new(Hidden, FeedForward, DecoderLayers, Heads, Queries, 0, false, Levels, true);

    /// <summary>One post-norm transformer encoder layer (DETR's).</summary>
    public long EncoderLayerParameterCount()
    {
        long d = Hidden, f = EncoderFeedForward;
        return 4 * (d * d + d) + (d * f + f) + (f * d + d) + 4 * d;
    }

    /// <summary>
    /// The pixel decoder: res5's input projection (1x1 with bias), the encoder and its 3x3 output convolution
    /// (bias-free, GroupNorm); for res4, res3 and res2 a bias-free 1x1 lateral and a bias-free 3x3 output convolution,
    /// each with GroupNorm; the 3x3 mask-feature convolution with bias.
    /// </summary>
    public long PixelDecoderParameterCount()
    {
        long d = Hidden;
        var channels = Backbone.Channels;
        long total = channels[3] * d + d + EncoderLayers * EncoderLayerParameterCount() + 9 * d * d + 2 * d;
        for (int i = 0; i < 3; i++) total += channels[i] * d + 2 * d + 9 * d * d + 2 * d;
        return total + 9 * d * d + d;
    }

    /// <summary>The text-space classifier: <c>class_embed</c> (bias-free) and the logit scale.</summary>
    public long ClassifierParameterCount() => Common.TextEmbeddingClassifier.TextSpaceHeadParameterCount(Hidden, TextDim);

    /// <summary>The built network's parameter count.</summary>
    public long ParameterCount()
        => Backbone.ParameterCount() + PixelDecoderParameterCount() + DecoderSpec.ParameterCount() + ClassifierParameterCount();

    /// <summary>
    /// The language encoder X-Decoder trains with (not built here): token and position embeddings, the transformer
    /// layers (pre-norm, 4x MLP), the final LayerNorm and <c>lang_proj</c>.
    /// </summary>
    public long LanguageEncoderParameterCount()
    {
        long w = TextWidth;
        long layer = 4 * (w * w + w) + 4 * w + (w * 4 * w + 4 * w) + (4 * w * w + w);
        return (long)Vocabulary * w + (long)TextContext * w + TextLayers * layer + 2 * w + w * TextDim;
    }

    private static int Gcd(int a, int b) => b == 0 ? a : Gcd(b, a % b);
}

/// <summary>
/// X-Decoder's network: the backbone, MaskFormer's <c>TransformerEncoderPixelDecoder</c>, the shared masked-attention
/// decoder (learned queries, no class layer) and the text-space classifier over the object queries.
/// </summary>
internal sealed class XDecoderNetwork<T>
{
    private const int EncoderBlockLayers = 8;
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly ConvolutionalLayer<T> _inputProjection;
    private readonly List<LayerBase<T>> _encoder = new();
    private readonly ConvolutionalLayer<T>[] _laterals = new ConvolutionalLayer<T>[3];
    private readonly GroupNormalizationLayer<T>[] _lateralNorms = new GroupNormalizationLayer<T>[3];
    private readonly ConvolutionalLayer<T>[] _outputs = new ConvolutionalLayer<T>[4];
    private readonly GroupNormalizationLayer<T>[] _outputNorms = new GroupNormalizationLayer<T>[4];
    private readonly ConvolutionalLayer<T> _maskFeatures;
    private readonly List<ILayer<T>> _decoderLayers;

    /// <summary>The prompt each class name fills (CLIP's canonical single prompt; the reference averages an 80-template ensemble).</summary>
    internal const string PromptTemplate = "a photo of a {0}.";

    /// <summary>The no-object text X-Decoder embeds as its last class (<c>get_text_embeddings(..., add_bgd=True)</c>).</summary>
    internal const string BackgroundText = "A background in coco.";

    /// <param name="engine">The engine.</param>
    /// <param name="layers">Receives the network's layers.</param>
    /// <param name="configuration">The configuration.</param>
    /// <param name="random">The initialization source.</param>
    /// <param name="classEmbeddings">The unit class embeddings <c>[E, K + 1]</c>, the last column "background".</param>
    /// <param name="suppliedBackbone">The backbone whose layers the model already holds, or null to build the configuration's.</param>
    public XDecoderNetwork(IEngine engine, List<LayerBase<T>> layers, XDecoderConfiguration configuration, Random random,
        Tensor<T> classEmbeddings, Common.IMultiScaleBackbone<T>? suppliedBackbone = null)
    {
        if (classEmbeddings is null) throw new ArgumentNullException(nameof(classEmbeddings));
        if (classEmbeddings.Rank != 2 || classEmbeddings.Shape[0] != configuration.TextDim || classEmbeddings.Shape[1] != configuration.Classes + 1)
            throw new ArgumentException(
                $"The class embeddings must be [{configuration.TextDim}, {configuration.Classes + 1}] (the classes and background).",
                nameof(classEmbeddings));
        _constructionEngine = engine;
        Configuration = configuration;
        TrainingRandom = random;
        int d = configuration.Hidden;
        if (d % configuration.Heads != 0 || d % configuration.EncoderHeads != 0)
            throw new ArgumentException("The attention heads must divide the hidden width.", nameof(configuration));
        if (configuration.Queries < 2)
            throw new ArgumentException("X-Decoder needs at least one object query besides the grounding query.", nameof(configuration));
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }

        Backbone = suppliedBackbone ?? Common.MultiScaleBackbones.Create(engine, layers, configuration.Backbone, random);
        var channels = Backbone.Channels;
        IActivationFunction<T> relu = new AiDotNet.ActivationFunctions.ReLUActivation<T>();
        _inputProjection = Own(ConvolutionalLayer<T>.WithInputDepth(channels[3], d, 1));
        for (int i = 0; i < configuration.EncoderLayers; i++)
        {
            for (int p = 0; p < 4; p++) _encoder.Add(Own(new DenseLayer<T>(d)));             // self-attention Q, K, V, O
            _encoder.Add(Own(new LayerNormalizationLayer<T>(d)));
            _encoder.Add(Own(new DenseLayer<T>(configuration.EncoderFeedForward, relu)));
            _encoder.Add(Own(new DenseLayer<T>(d)));
            _encoder.Add(Own(new LayerNormalizationLayer<T>(d)));
        }
        _outputs[3] = Own(ConvolutionalLayer<T>.WithInputDepth(d, d, 3, 1, 1, biasMode: Enums.BiasMode.Never));
        _outputNorms[3] = Own(new GroupNormalizationLayer<T>(configuration.Groups, d, 1e-5));
        for (int i = 2; i >= 0; i--)
        {
            _laterals[i] = Own(ConvolutionalLayer<T>.WithInputDepth(channels[i], d, 1, biasMode: Enums.BiasMode.Never));
            _lateralNorms[i] = Own(new GroupNormalizationLayer<T>(configuration.Groups, d, 1e-5));
            _outputs[i] = Own(ConvolutionalLayer<T>.WithInputDepth(d, d, 3, 1, 1, biasMode: Enums.BiasMode.Never));
            _outputNorms[i] = Own(new GroupNormalizationLayer<T>(configuration.Groups, d, 1e-5));
        }
        _maskFeatures = Own(ConvolutionalLayer<T>.WithInputDepth(d, d, 3, 1, 1));

        Spec = configuration.DecoderSpec;
        _decoderLayers = Common.Mask2FormerTransformerDecoder.CreateLayers<T>(Spec).ToList();
        layers.AddRange(_decoderLayers.Cast<LayerBase<T>>());
        Classifier = new Common.TextSpaceClassifierHead<T>(engine, d, classEmbeddings);
        Own(Classifier.Projection);
        Own(Classifier.LogitScale);
        Classifier.Initialize(random);
    }

    public XDecoderConfiguration Configuration { get; }

    /// <summary>The model's seeded generator (it first initializes the backbone), which draws the set-prediction loss's
    /// sampled mask points.</summary>
    internal Random TrainingRandom { get; }

    public Common.Mask2FormerDecoderSpec Spec { get; }

    public Common.IMultiScaleBackbone<T> Backbone { get; }

    /// <summary>The text-space classifier: <c>class_embed</c>, <c>logit_scale</c> and the class embeddings.</summary>
    internal Common.TextSpaceClassifierHead<T> Classifier { get; }

    /// <summary>
    /// The class embeddings <c>[E, K + 1]</c> (unit columns; the last is "background", the no-object class): the text
    /// encoder's embeddings of the class names, or a fixed orthonormal set without one.
    /// </summary>
    internal Tensor<T> ClassEmbeddings => Classifier.ClassEmbeddings;

    /// <summary>The pixel decoder: the mask features <c>[B, D, H/4, W/4]</c> and the 1/32, 1/16 and 1/8 outputs.</summary>
    public (Tensor<T> MaskFeatures, List<Common.Mask2FormerMemoryLevel<T>> Levels) Encode(Tensor<T> image)
    {
        var features = Backbone.Forward(image);
        int d = Configuration.Hidden;
        var source = _inputProjection.Forward(features[3]);
        int b = source.Shape[0], h = source.Shape[2], w = source.Shape[3], hw = h * w;
        var tokens = _engine.TensorPermute(_engine.Reshape(source, new[] { b, d, hw }), new[] { 0, 2, 1 });   // [B, HW, D]
        var position = _engine.TensorBroadcastTo(
            _engine.Reshape(Common.Mask2FormerTransformerDecoder.SinePositionEmbedding<T>(d, h, w), new[] { 1, hw, d }), new[] { b, hw, d });
        for (int l = 0; l < Configuration.EncoderLayers; l++)
        {
            int s = l * EncoderBlockLayers;
            var positioned = _engine.TensorAdd(tokens, position);
            var attended = Common.Mask2FormerTransformerDecoder.Attend(Rows(_encoder[s], positioned), Rows(_encoder[s + 1], positioned),
                Rows(_encoder[s + 2], tokens), Configuration.EncoderHeads, null);
            tokens = Rows(_encoder[s + 4], _engine.TensorAdd(tokens, Rows(_encoder[s + 3], attended)));
            tokens = Rows(_encoder[s + 7], _engine.TensorAdd(tokens, Rows(_encoder[s + 6], Rows(_encoder[s + 5], tokens))));
        }
        var y = _engine.Reshape(_engine.TensorPermute(tokens, new[] { 0, 2, 1 }), new[] { b, d, h, w });
        y = _engine.ReLU(_outputNorms[3].Forward(_outputs[3].Forward(y)));
        var levels = new List<Common.Mask2FormerMemoryLevel<T>> { Level(y) };
        for (int i = 2; i >= 0; i--)
        {
            var lateral = _lateralNorms[i].Forward(_laterals[i].Forward(features[i]));
            var fused = _engine.TensorAdd(lateral,
                _engine.Interpolate(y, new[] { lateral.Shape[2], lateral.Shape[3] }, AiDotNet.Tensors.Engines.InterpolateMode.Nearest, false));
            y = _engine.ReLU(_outputNorms[i].Forward(_outputs[i].Forward(fused)));
            if (levels.Count < XDecoderConfiguration.Levels) levels.Add(Level(y));
        }
        return (_maskFeatures.Forward(y), levels);
    }

    /// <summary>The predictions of the object queries (the initial queries, then one per decoder layer).</summary>
    public IReadOnlyList<Common.Mask2FormerPrediction<T>> Forward(Tensor<T> image)
    {
        var (maskFeatures, levels) = Encode(image);
        int b = maskFeatures.Shape[0], d = maskFeatures.Shape[1], h = maskFeatures.Shape[2], w = maskFeatures.Shape[3];
        var predictions = Common.Mask2FormerTransformerDecoder.Run(_decoderLayers, 0, Spec, levels,
            _engine.Reshape(maskFeatures, new[] { b, d, h * w }), h, w, null);
        return predictions.Select(Classify).ToList();
    }

    /// <summary>
    /// X-Decoder's classifier on the object queries (all but the last): <c>exp(logit_scale)</c> times the cosine
    /// similarity of <c>LN(q) class_embed</c> to the class embeddings.
    /// </summary>
    private Common.Mask2FormerPrediction<T> Classify(Common.Mask2FormerPrediction<T> prediction)
    {
        var queries = prediction.Queries;
        int b = queries.Shape[0], n = queries.Shape[1] - 1, d = queries.Shape[2];
        int hw = prediction.MaskLogits.Shape[2];
        var objects = _engine.TensorSlice(queries, new[] { 0, 0, 0 }, new[] { b, n, d });
        var masks = _engine.TensorSlice(prediction.MaskLogits, new[] { 0, 0, 0 }, new[] { b, n, hw });
        var logits = Classifier.Logits(objects);                                                          // [B, N, K + 1]
        return new Common.Mask2FormerPrediction<T>(masks, logits, prediction.Height, prediction.Width);
    }

    private Common.Mask2FormerMemoryLevel<T> Level(Tensor<T> y)
        => new(_engine.Reshape(y, new[] { y.Shape[0], y.Shape[1], y.Shape[2] * y.Shape[3] }), y.Shape[2], y.Shape[3]);

    private static Tensor<T> Rows(ILayer<T> layer, Tensor<T> x) => Common.KMaXTransformerDecoder.Rows(layer, x);
}
