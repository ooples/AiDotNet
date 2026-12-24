using AiDotNet.LearningRateSchedulers;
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

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// UNINEXT: Universal Instance Perception as Object Discovery and Retrieval.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> UNINEXT reformulates over 10 different instance perception tasks into a
/// unified "discover and retrieve" framework. Whether you need object detection, instance segmentation,
/// single-object tracking, multi-object tracking, video instance segmentation, or referring expression
/// segmentation, UNINEXT handles them all with one model by using task-specific prompt embeddings.
///
/// Common use cases:
/// - Multi-task instance perception (detection + segmentation + tracking)
/// - Video object segmentation with tracking
/// - Referring expression comprehension (find object from text description)
/// - SOTA results on 20+ benchmarks simultaneously
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Unified query representation for all instance perception tasks
/// - Task-specific prompt embeddings select which task to perform
/// - Backbone: ResNet-50, Swin-L, or ViT-H
/// - Deformable transformer encoder-decoder
/// - SOTA on 20+ benchmarks across detection, segmentation, tracking
/// </para>
/// <para>
/// <b>Reference:</b> Yan et al., "Universal Instance Perception as Object Discovery and Retrieval",
/// CVPR 2023.
/// </para>
/// <para>
/// <b>Implementation status:</b> the native layers are UNINEXT's visual architecture (MasterBin-IIAU/UNINEXT, R50
/// image-level config): a ResNet-50 (or Swin-L) backbone, a 6-layer multi-scale deformable encoder over four levels
/// with a stride-4 FPN, and a Deformable DETR / DINO-style decoder that selects 900 queries from the encoder's top
/// proposals (scored by a one-logit object head) and refines learnable content queries at those boxes through 6
/// deformable layers with per-layer box-refinement heads and look-forward-twice boxes. Objects are retrieved by prompts:
/// the prompt embeddings (the <c>textEncoder</c> constructor's encodings of <see cref="UNINEXTOptions.ClassNames"/>, or
/// of a referring expression in <see cref="SegmentFromExpression"/>) and the projected image levels update each other in
/// a bi-directional cross-attention early-fusion block before the encoder, and each layer scores its queries against the
/// fused prompts (<c>VL_Align</c>) instead of a linear class head. Masks come from UNINEXT's CondInst head: a controller
/// turns each query into the weights of three 1x1 dynamic convolutions run on a mask branch over the encoder's stride-8
/// to -32 levels with the query's relative coordinates. An IoU branch per layer scores each box's quality, and objects are
/// ranked by <c>sqrt(retrieval probability * IoU probability)</c>. Training follows image_joint_r50.yaml: DINO's
/// contrastive denoising queries (100 positive and negative noised copies of the objects, labelled by the dynamic label
/// encoder of the pooled prompts), the attention dropout of the fusion block, SimOTA's dynamic-k matching of the decoder
/// layers (the encoder output keeps the Hungarian matcher) with every term normalized by the matched pairs, and the IoU
/// branch's BCE loss. With a token-level encoder (<see cref="ITokenTextEncoder{T}"/>, such as
/// <see cref="AiDotNet.VisionLanguage.Encoders.BertTextEncoder{T}"/>) the prompts are as the paper's: the class names
/// joined into one caption <c>"name1. name2. ..."</c> (<c>coco_dataset_mapper.create_queries_and_maps</c>), its BERT
/// last-layer token features (<c>bert_model.py</c>) fused with the padding masked out (<c>attention_mask_l</c>), pooled over
/// the valid tokens (<c>agg_lang_feat</c>), and each class scored as the mean of its tokens' retrieval logits
/// (<c>convert_grounding_to_od_logits</c>); a referring expression is scored by its <c>[CLS]</c> token
/// (<c>positive_map_label_to_token = {1: [0]}</c>). An encoder that yields only a pooled embedding gives one embedding per
/// class name (or expression), each treated as a single-token prompt (without a text encoder they are a fixed orthogonal
/// set). Given a <see cref="AiDotNet.VisionLanguage.Encoders.BertTextEncoder{T}"/>, BERT trains with the model as the
/// paper's (<c>FREEZE_TEXT_ENCODER = False</c>, <c>config.py</c>): UNINEXT owns a copy of it (its parameters among the
/// model's, saved and restored with them) that re-encodes the caption on every step at <c>LANG_LR</c> 1e-5
/// (<c>train_net.py</c> <c>build_optimizer</c>), and the class loss is the token-level sigmoid focal loss against the
/// caption's positive map over its valid tokens (<c>loss_labelsVL</c>, <c>token_sigmoid_binary_focal_loss</c>), the
/// mean-of-tokens class scores serving inference and the matching cost (<c>compute_cost</c>'s <c>.mean(-1)</c>).
/// Difference from the paper: the mask loss reads every pixel of every matched query's mask. The ViT-H variant is not
/// supported.
/// </para>
/// <para>Native checkpoints must include the registered deformable encoder and decoder weights.
/// Compatible layouts load in place. Use the original release to open older checkpoints whose
/// weights cannot be mapped to this graph. Loading such a checkpoint throws <see cref="System.IO.InvalidDataException"/>.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a UNINEXT model for unified instance perception (detection + segmentation + tracking)
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 80);
/// var model = new UNINEXT&lt;double&gt;(architecture, options: new UNINEXTOptions { NumClasses = 80 });
///
/// // Or load a pre-trained ONNX model for multi-task instance perception
/// var onnxModel = new UNINEXT&lt;double&gt;(architecture, "uninext.onnx", options: new UNINEXTOptions { NumClasses = 80 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelTask(ModelTask.Detection)]
[ModelTask(ModelTask.Tracking)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Universal Instance Perception as Object Discovery and Retrieval", "https://arxiv.org/abs/2303.06674", Year = 2023, Authors = "Yan et al.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 0.0002, WeightDecay = 0.05, MaxGradientNorm = 0.1,
                Schedule = LearningRateSchedulerType.MultiStep, DecayRate = 0.1, MilestoneFractions = [0.8333],
                Source = "Yan et al. 2023, projects/UNINEXT/configs/image_joint_r50.yaml SOLVER: AdamW with BASE_LR 0.0002 and weight decay 0.05, BACKBONE_MULTIPLIER 0.1, LINEAR_PROJ_MULTIPLIER 0.1 (uninext/config.py), full-model gradient clipping at 0.1, and the rate decayed by detectron2's default GAMMA 0.1 at STEPS (76658,) of MAX_ITER 91990.")]
public partial class UNINEXT<T> : Common.PanopticSegmentationBase<T>, AiDotNet.Interfaces.ITrainingObjectiveProvider<T>
{
    private readonly UNINEXTOptions _options;

    #region Fields

    // Only UNINEXT's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from PanopticSegmentationBase -> SegmentationModelBase.
    private readonly int _numQueries;
    private readonly UNINEXTModelSize _modelSize;
    // The paper's backbone, deformable pixel decoder and query decoder, held in Layers in that order.
    private readonly Common.MaskDinoNetworkConfiguration _configuration;
    private Common.MaskDinoNetwork<T>? _network;
    private protected override bool RequiresComponentCheckpoint => _network is not null;

    // Draws the set-prediction loss's sampled points. The network shares this instance; as the model's own field it is part
    // of the model's state, so a clone or a restored checkpoint continues the stream.
    private Random? _trainingRandom;
    private bool _lazyShapesResolved;
    // The caller's loss function, null when none was given (then the set-prediction loss trains). A clone replays the
    // constructor with this, not with the base's resolved LossFunction, so it trains the same objective.
    private ILossFunction<T>? _lossFunction;
    private bool _usesSetPredictionLoss => _lossFunction is null;
    // The prompt encoder (BERT in the paper), null when the class prompts are the fixed fallback set.
    private readonly ITextEncoder<T>? _textEncoder;
    // The class prompts [K, Dl]: the text encoder's encodings of the class names (model state); with a token-level encoder
    // the caption's token features [L, Dl].
    private Tensor<T>? _classPrompts;
    // With a token-level encoder: the caption's valid-token mask [L] and its class map [L, K] (re-derived from the encoder
    // at construction); null for pooled prompts.
    private Tensor<T>? _classMask;
    private Tensor<T>? _classMap;
    // The class names the class prompts, mask and map were derived from (the prompt state is valid only for these).
    private string[]? _promptClassNames;
    // With a BertTextEncoder: UNINEXT's own trainable BERT (its layers in Layers, trained at LANG_LR) and the caption's
    // token ids and valid tokens, re-encoded on every forward.
    private BertNetwork<T>? _bert;
    private int[]? _captionIds;
    private bool[]? _captionValid;

    #endregion

    #region Properties

    // SupportsTraining, NumClasses, InputHeight, InputWidth and IsOnnxMode are inherited from
    // SegmentationModelBase and say exactly the same thing.
    internal bool UseNativeMode => _useNativeMode;
    internal UNINEXTModelSize ModelSize => _modelSize;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes UNINEXT in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW as in the paper).</param>
    /// <param name="lossFunction">Loss function (default: CrossEntropyLoss).</param>
    /// <param name="numClasses">Number of output classes (default: 80 for COCO).</param>
    /// <param name="numQueries">Number of object queries (default: 300).</param>
    /// <param name="modelSize">Backbone size (default: R50).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable UNINEXT model. Task-specific prompts are embedded
    /// with the queries so the model knows which of 10+ tasks to perform during inference.
    /// </para>
    /// </remarks>
    // The shipped optional-argument constructor is kept (binary compatibility) beside the wider text-encoder one; without a
    // text encoder the class prompts are a fixed orthogonal set.
#pragma warning disable RS0027
    public UNINEXT(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        UNINEXTOptions? options = null)
        : this(options ?? new UNINEXTOptions(), architecture, optimizer, lossFunction, null)
    {
    }
#pragma warning restore RS0027

    /// <summary>
    /// Initializes UNINEXT in native (trainable) mode with a prompt encoder (BERT-base in the paper): the class prompts are
    /// its encodings of <see cref="UNINEXTOptions.ClassNames"/>, and <see cref="SegmentFromExpression"/> encodes referring
    /// expressions with it.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">The prompt encoder; its embedding width sets the fusion and retrieval heads' prompt width.</param>
    /// <param name="optimizer">Gradient-based optimizer (null: the paper's AdamW).</param>
    /// <param name="lossFunction">Loss function (null: UNINEXT's set-prediction loss).</param>
    /// <param name="options">Optional model options; <see cref="UNINEXTOptions.ClassNames"/> names the classes.</param>
    // Optional arguments on both native constructors: the clone engine rebuilds a model through this one, passing null
    // for a loss function or optimizer the model was built without, which only an optional parameter accepts.
#pragma warning disable RS0026, RS0027
    public UNINEXT(
        NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        UNINEXTOptions? options = null)
        : this(options ?? new UNINEXTOptions(), architecture, optimizer, lossFunction,
               textEncoder ?? throw new ArgumentNullException(nameof(textEncoder)))
    {
    }
#pragma warning restore RS0026, RS0027

    private UNINEXT(
        UNINEXTOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction,
        ITextEncoder<T>? textEncoder)

        // The base resolves options.NumClasses/native-mode, and defaults `optimizer` LAZILY via
        // CreateDefaultOptimizer() - which is why null is passed straight through instead of
        // `optimizer ?? new AdamWOptimizer<...>(this)`, an expression that cannot appear in a
        // constructor initializer.
        : base(architecture, optimizer, Common.IgnoreIndexCrossEntropyLoss<T>.Resolve(lossFunction, options.IgnoreIndex, options.NumClasses), options.NumClasses,
               Math.Max(1, options.NumClasses / 3), options.NumClasses - Math.Max(1, options.NumClasses / 3))
    {
        options.Validate();
        _options = options;
        Options = _options;
        // The network clips at the solver's full-model norm, so the step has one bound and not min(MaxGradNorm, 1).
        MaxGradNorm = NumOps.FromDouble(options.MaxGradNorm);
        // UNINEXT's own detection-scale defaults, which differ from the base's 512x512.
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 800;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1333;
        _numQueries = options.NumQueries;
        _modelSize = options.ModelSize;

        _lossFunction = lossFunction;
        _textEncoder = textEncoder;
        _configuration = CreateConfiguration(options, _height, _width, _channels, textEncoder?.TextEmbeddingDimension);
        InitializeLayers();
    }

    /// <summary>
    /// Initializes UNINEXT in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="numClasses">Number of output classes (default: 80).</param>
    /// <param name="numQueries">Number of object queries (default: 300).</param>
    /// <param name="modelSize">Backbone size for metadata (default: R50).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained UNINEXT from ONNX for fast multi-task inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
#pragma warning disable RS0027
    public UNINEXT(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        UNINEXTOptions? options = null)
        : this(options ?? new UNINEXTOptions(), architecture, onnxModelPath)
    {
    }
#pragma warning restore RS0027

    private UNINEXT(
        UNINEXTOptions options,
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
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 800;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 1333;
        _numQueries = options.NumQueries;
        _modelSize = options.ModelSize;

        _configuration = CreateConfiguration(options, _height, _width, _channels);

        InitializeLayers();
    }

    #endregion

    #region Public Methods

    /// <summary>
    /// Runs a forward pass through UNINEXT for unified instance perception.
    /// </summary>
    /// <param name="input">The input image tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>Per-pixel segmentation logits tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pass an image to get unified instance perception predictions.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? Forward(input) : PredictOnnx(input);
    }

    /// <summary>
    /// Referring-expression segmentation (UNINEXT's grounding task): the expression is encoded as the only prompt, fused
    /// with the image, and the query that retrieves it best gives the mask.
    /// </summary>
    /// <param name="image">The image <c>[C, H, W]</c> (or a batch of one, <c>[1, C, H, W]</c>).</param>
    /// <param name="expression">The referring expression, e.g. "the man in the red shirt".</param>
    /// <returns>The referred object's binary mask <c>[1, H, W]</c> (its mask logits above 0) with its confidence (the mean
    /// mask probability) and box.</returns>
    /// <exception cref="InvalidOperationException">The model has no text encoder or runs an ONNX model.</exception>
    public AiDotNet.Interfaces.ReferringSegmentationResult<T> SegmentFromExpression(Tensor<T> image, string expression)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (expression is null) throw new ArgumentNullException(nameof(expression));
        var encoder = _textEncoder ?? throw new InvalidOperationException(
            "Referring-expression segmentation needs the prompt encoder: construct UNINEXT with a text encoder.");
        if (!_useNativeMode) throw new InvalidOperationException("Referring-expression segmentation needs the native model.");
        var network = _network ?? throw new InvalidOperationException("The native network is not initialized.");
        bool hasBatch = image.Rank == 4;
        if (hasBatch && image.Shape[0] != 1) throw new ArgumentException("SegmentFromExpression takes one image.", nameof(image));
        var batched = hasBatch ? image : AddBatchDimension(image);
        // Evaluation mode as in Predict: BERT's dropout would otherwise draw a different encoding on every call.
        var logits = RunInEvaluationMode(() =>
        {
            IReadOnlyList<Common.MaskDinoPrediction<T>> predictions;
            if (encoder is ITokenTextEncoder<T> tokenEncoder)
            {
                // The expression's tokens, scored by its [CLS] token (positive_map_label_to_token = {1: [0]}); with the
                // model's own (fine-tuned) BERT when it has one.
                Tensor<T> tokenFeatures, tokenMask;
                if (_bert is not null && encoder is AiDotNet.VisionLanguage.Encoders.BertTextEncoder<T> bertEncoder)
                {
                    var (ids, valid) = bertEncoder.Tokenize(expression);
                    tokenFeatures = EncodeTokenIds(_bert, ids, valid);
                    tokenMask = TokenMask(valid);
                }
                else
                {
                    (tokenFeatures, tokenMask) = tokenEncoder.EncodeTokens(expression);
                    ValidTokenCount(tokenMask);
                }
                int tokenCount = tokenFeatures.Shape[0];
                var clsMap = new double[tokenCount];
                clsMap[0] = 1.0;
                var layout = new Common.PromptTokens<T>(Engine.Reshape(tokenMask, new[] { 1, tokenCount }),
                    new Tensor<double>(clsMap, new[] { tokenCount, 1 }).Cast<T>());
                predictions = network.Forward(batched, prompts: Engine.Reshape(tokenFeatures, new[] { 1, tokenCount, tokenFeatures.Shape[1] }), layout: layout);
            }
            else
            {
                var prompt = Common.TextEmbeddingClassifier.Encode(encoder, new[] { expression });
                predictions = network.Forward(batched, prompts: Engine.Reshape(prompt, new[] { 1, 1, prompt.Shape[1] }));
            }
            var final = predictions[predictions.Count - 1];
            // The referred object is the query with the highest score (retrieval x IoU, UNINEXT_IMG.inference).
            var scores = Common.MaskDinoNetwork<T>.ClassScores(Engine, final).Cast<double>().ToArray();
            int best = 0;
            for (int q = 1; q < scores.Length; q++) if (scores[q] > scores[best]) best = q;
            int hw = final.Height * final.Width;
            var mask = Engine.Reshape(Engine.TensorSlice(final.MaskLogits, new[] { 0, best, 0 }, new[] { 1, 1, hw }), new[] { 1, 1, final.Height, final.Width });
            return Engine.Reshape(AiDotNet.ComputerVision.Segmentation.SpatialResampling.Resize(Engine, mask, batched.Shape[2], batched.Shape[3]),
                new[] { 1, batched.Shape[2], batched.Shape[3] });
        });

        return Common.ReferringSegmentationBase<T>.BuildResult(Engine, NumOps, logits, 0.5, expression);
    }

    #endregion

    #region Private Methods

    /// <summary>
    /// UNINEXT's visual network for <paramref name="options"/> (Yan et al. 2023, Sec. 4.1, Deformable DETR / DINO
    /// settings): the R50 or Swin-L backbone, the 6-layer deformable encoder over four levels and a decoder of 900
    /// queries selected from the encoder's proposals, 6 deformable layers with per-layer box refinement heads.
    /// </summary>
    /// <remarks>The prompt heads follow <c>uninext/config.py</c> (<c>LANG_DIM</c> <paramref name="textDim"/>, the text encoder's width, 768 for BERT-base without one;
    /// <c>VL_HIDDEN_DIM</c> 2048 with 8 heads; one fusion layer) and image_joint_r50.yaml (<c>LOOK_FORWARD_TWICE</c>,
    /// <c>MIXED_SELECTION</c>, <c>STILL_CLS_FOR_ENCODER</c>, <c>USE_IOU_BRANCH</c>, <c>USE_DINO</c> with <c>DN_NUMBER</c> 100
    /// and <c>DYNAMIC_LABEL_ENC</c>); the Deformable DETR encoder has no FPN level.</remarks>
    internal static Common.MaskDinoNetworkConfiguration CreateConfiguration(UNINEXTOptions options, int height, int width, int channels = 3,
        int? textDim = null)
    {
        var backbone = options.ModelSize == UNINEXTModelSize.SwinLarge
            ? Common.MultiScaleBackboneConfiguration.Swin(192, new[] { 2, 2, 18, 2 }, new[] { 6, 12, 24, 48 }, 12, height, width, 0.3, channels)
            : Common.MultiScaleBackboneConfiguration.ResNet(new[] { 3, 4, 6, 3 }, channels);
        var configuration = options.ArchitectureOverride;
        if (configuration is null)
        {
            var paper = Common.MaskDinoNetworkConfiguration.MaskDino(backbone, options.NumClasses, options.NumQueries, decoderLayers: 6,
                perLayerBoxHeads: true, denoisingQueries: 100, lookForwardTwice: true, maskBoxInitialization: false);
            configuration = paper with
            {
                Pixel = paper.Pixel with { MaskFeaturePyramid = false },
                Uninext = new Common.UninextHeadConfiguration(textDim ?? BertBaseWidth, 2048, 8),
            };
        }

        if (configuration.Uninext is null)
            throw new ArgumentException("UNINEXT's configuration needs its prompt-retrieval heads (UninextHeadConfiguration).", nameof(options));
        if (textDim is int promptWidth && configuration.Uninext.TextDim != promptWidth)
            throw new ArgumentException($"The configuration's prompt width is {configuration.Uninext.TextDim} but the text encoder's is {textDim}.", nameof(options));
        return configuration with { Classes = options.NumClasses, Dropout = options.DropRate };
    }

    /// <summary>BERT-base's hidden width (<c>LANG_DIM</c>), the prompt width without a text encoder.</summary>
    private const int BertBaseWidth = 768;

    /// <summary>The class prompts <c>[B, K, Dl]</c> (or the caption's tokens <c>[B, L, Dl]</c>) for a batch of
    /// <paramref name="batch"/>.</summary>
    private Tensor<T> ClassPrompts(int batch)
    {
        var prompts = _bert is not null ? EncodeCaption()
            : _classPrompts ?? throw new InvalidOperationException("The class prompts are not initialized.");
        int k = prompts.Shape[0], dim = prompts.Shape[1];
        return Engine.TensorBroadcastTo(Engine.Reshape(prompts, new[] { 1, k, dim }), new[] { batch, k, dim });
    }

    /// <summary>The caption's token layout for a batch of <paramref name="batch"/>, or null for pooled class prompts.</summary>
    private Common.PromptTokens<T>? ClassTokens(int batch)
    {
        if (_classMask is null) return null;
        int l = _classMask.Shape[0];
        return new Common.PromptTokens<T>(Engine.TensorBroadcastTo(Engine.Reshape(_classMask, new[] { 1, l }), new[] { batch, l }), _classMap);
    }

    /// <summary>
    /// The class-name caption as UNINEXT builds it (<c>coco_dataset_mapper.create_queries_and_maps</c>: the names joined by
    /// <c>". "</c>): its token features <c>[L, Dl]</c>, valid-token mask <c>[L]</c> and class map <c>[L, K]</c> (class
    /// <c>k</c> averages its word pieces). The caption's word pieces are each name's followed by the separator's, after
    /// <c>[CLS]</c>, as WordPiece splits words and punctuation independently; a caption cut short by the encoder's length,
    /// or an encoder that tokenizes otherwise, throws rather than misplacing a class.
    /// </summary>
    private static (Tensor<T> Tokens, Tensor<T> Mask, Tensor<T> ClassMap) ClassCaption(ITokenTextEncoder<T> encoder, IReadOnlyList<string> names)
    {
        const string separator = ". ";
        var bert = encoder as AiDotNet.VisionLanguage.Encoders.BertTextEncoder<T>;
        // Content word pieces of a text: the tokenizer's count for BERT, else the encoder's valid tokens less [CLS] and [SEP].
        int Pieces(string text) => bert is not null ? bert.ContentTokenCount(text) : ValidTokenCount(encoder.EncodeTokens(text).mask) - 2;
        var (tokens, captionMask) = encoder.EncodeTokens(string.Join(separator, names));
        return (tokens, captionMask, CaptionClassMap(tokens.Shape[0], ValidTokenCount(captionMask), names, Pieces));
    }

    /// <summary>
    /// The number of valid tokens in an attention mask <c>[L]</c>, which must come before every padding token
    /// (<see cref="ITokenTextEncoder{T}"/>'s layout): the class map and the [CLS] score read tokens by position.
    /// </summary>
    /// <exception cref="InvalidOperationException">The mask has no valid token, or a valid token after padding.</exception>
    private static int ValidTokenCount(Tensor<T> mask)
    {
        var values = mask.Cast<double>().ToArray();
        int valid = values.Count(v => v > 0.5);
        if (valid == 0 || values.Take(valid).Any(v => v <= 0.5))
            throw new InvalidOperationException(
                "The token text encoder must return the [CLS] token first and pad on the right; its attention mask has padding before a valid token.");
        return valid;
    }

    /// <summary>The class map <c>[L, K]</c> of a caption of <paramref name="length"/> tokens (<paramref name="valid"/> of
    /// them real) built from <paramref name="names"/> joined by <c>". "</c>, given each text's word-piece count.</summary>
    [AiDotNet.Attributes.ScalarKernel("Host positive map of the class-name caption, built once.")]
    private static Tensor<T> CaptionClassMap(int length, int valid, IReadOnlyList<string> names, Func<string, int> pieces)
    {
        const string separator = ". ";
        int l = length, k = names.Count;
        var counts = names.Select(pieces).ToArray();
        for (int i = 0; i < k; i++)
            if (counts[i] < 1) throw new ArgumentException($"The class name '{names[i]}' has no tokens.", nameof(names));
        int separatorPieces = pieces(separator.Trim());
        int expected = 2 + counts.Sum() + (k - 1) * separatorPieces;
        if (valid != expected)
            throw new InvalidOperationException(
                $"The class-name caption has {valid} valid tokens where its names and separators make {expected}: it is longer than the "
                + "text encoder's length (raise BertTextEncoderOptions.MaxLength) or the encoder does not tokenize words independently.");
        var map = new double[l * k];
        int position = 1;                                                                               // after [CLS]
        for (int i = 0; i < k; i++)
        {
            for (int j = 0; j < counts[i]; j++) map[(position + j) * k + i] = 1.0 / counts[i];
            position += counts[i] + separatorPieces;
        }
        return new Tensor<double>(map, new[] { l, k }).Cast<T>();
    }

    /// <summary>UNINEXT's own BERT's last hidden states <c>[L, Dl]</c> of the class-name caption (on the tape in training,
    /// so BERT trains with the model).</summary>
    private Tensor<T> EncodeCaption()
    {
        var bert = _bert ?? throw new InvalidOperationException("The model has no BERT of its own.");
        return EncodeTokenIds(bert, _captionIds ?? throw new InvalidOperationException("The caption is not tokenized."),
            _captionValid ?? throw new InvalidOperationException("The caption is not tokenized."));
    }

    /// <summary>The last hidden states <c>[L, Dl]</c> of token ids with their padding masked out of the attention.</summary>
    private Tensor<T> EncodeTokenIds(BertNetwork<T> bert, int[] ids, bool[] valid)
    {
        int l = ids.Length;
        var input = new int[1, l];
        var keys = new bool[1, l];
        for (int i = 0; i < l; i++)
        {
            input[0, i] = ids[i];
            keys[0, i] = valid[i];
        }
        return Engine.Reshape(bert.Encode(input, attentionMask: BertNetwork<T>.KeyMask(keys)), new[] { l, bert.Configuration.Hidden });
    }

    /// <summary>The valid-token mask <c>[L]</c> of <paramref name="valid"/>.</summary>
    private static Tensor<T> TokenMask(bool[] valid)
        => new Tensor<double>(valid.Select(v => v ? 1.0 : 0.0).ToArray(), new[] { valid.Length }).Cast<T>();

    /// <inheritdoc />
    /// <remarks>
    /// Backbone, pixel decoder and query decoder, then MaskFormer semantic inference on the last decoder layer's
    /// prediction: per-class log scores <c>[B, K, H, W]</c> at the input size. Layers supplied through
    /// <c>Architecture.Layers</c> run as a sequential chain instead.
    /// </remarks>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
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
            var predictions = _network.Forward(input, prompts: ClassPrompts(input.Shape[0]), layout: ClassTokens(input.Shape[0]), training: IsTrainingMode);
            output = Common.MaskDinoNetwork<T>.SemanticInference(Engine, predictions[predictions.Count - 1], input.Shape[2], input.Shape[3]);
        }

        if (!hasBatch) output = RemoveBatchDimension(output);
        return output;
    }

    /// <summary>
    /// The training forward: the same semantic scores <see cref="Forward"/> returns (the network is not a sequential
    /// chain, so the base layer walk would train a different tensor). The layer seeds are wired first, as the base does.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        EnsureLayerRandomSeedsWired();
        return Forward(input);
    }

    /// <summary>
    /// UNINEXT's solver (projects/UNINEXT/configs/image_joint_r50.yaml, uninext/config.py and train_net.py build_optimizer):
    /// AdamW at 2e-4 with weight decay 0.05 on every parameter, the backbone and the deformable sampling offsets at 0.1x,
    /// and full-model gradient clipping at <c>MaxGradNorm</c> (0.1).
    /// </summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        if (_network is null) return base.CreateDefaultOptimizer();
        // A fine-tuned BERT trains at LANG_LR 1e-5 (train_net.py build_optimizer: "text_encoder" keys), 1e-5 / 2e-4 of the base.
        var solver = new Common.DetectronSolver(2e-4, 0.05, BackboneMultiplier: 0.1, ClipValue: _options.MaxGradNorm, NoNormDecay: false, NoEmbeddingDecay: false,
            SamplingOffsetMultiplier: 0.1, LanguageMultiplier: 1e-5 / 2e-4);
        return PaperOptimizerFactory.VerifyHandBuilt(this, solver.Create(CollectTrainableParameters(), _network.BackboneLayers,
            Enumerable.Empty<ILayer<T>>(), LayersIncludingComponents().Cast<object?>().Concat(_network.ParameterModules()), _bert?.OwnedLayers));
    }

    /// <inheritdoc />
    /// <remarks>A loss configured after construction replaces the set-prediction objective, as the constructor's does.</remarks>
    private protected override void OnLossFunctionConfigured(ILossFunction<T> lossFunction) => _lossFunction = lossFunction;

    /// <inheritdoc />
    /// <remarks>The optimizer built on supplied layers clips at <c>MaxGradNorm</c> too, the network's norm.</remarks>
    private protected override double DefaultGradientClipNorm => _options.MaxGradNorm;

    /// <summary>
    /// Trains with UNINEXT's set-prediction loss (focal class, focal mask and Dice, box L1 and GIoU and the IoU branch's
    /// BCE over the encoder output, every decoder layer and the denoising queries, SimOTA-matched) when no loss function
    /// was given.
    /// </summary>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
    {
        if (!_usesSetPredictionLoss || _network is null) return false;
        if (!_useNativeMode) throw new NotSupportedException("Training is not supported in ONNX inference mode.");
        TrainWithCustomObjective(input, expected, SetPredictionLoss, Optimizer);
        return true;
    }

    /// <inheritdoc />
    /// <remarks>The rule's own condition: on supplied whole-network layers there is no native network, and the standard
    /// step trains them.</remarks>
    private protected override bool LearningRuleTakesStep(Tensor<T> input, Tensor<T> target)
        => _usesSetPredictionLoss && _network is not null;

    /// <summary>The set-prediction loss of one training batch, recomputed from the input.</summary>
    internal Tensor<T> SetPredictionLoss(Tensor<T> input, Tensor<T> expected) => SetPredictionShares(new[] { (input, expected) })(0);

    /// <inheritdoc />
    /// <remarks>Gradient accumulation trains the set-prediction loss too: each part's share is normalized by each
    /// prediction's SimOTA matched pairs over the whole batch, as one step on it is.</remarks>
    private protected override Func<int, Tensor<T>>? AccumulatedObjective(IReadOnlyList<(Tensor<T> Input, Tensor<T> Target)> parts)
    {
        if (parts.Count == 0 || !LearningRuleTakesStep(parts[0].Input, parts[0].Target)) return null;
        if (!_useNativeMode) throw new NotSupportedException("Training is not supported in ONNX inference mode.");
        return SetPredictionShares(parts);
    }

    // The set-prediction loss of a batch given in parts, as each part's share (MaskDinoSetLoss.Shares).
    private Func<int, Tensor<T>> SetPredictionShares(IReadOnlyList<(Tensor<T> Input, Tensor<T> Target)> parts)
    {
        var network = _network ?? throw new InvalidOperationException("The native network is not initialized.");
        return Common.MaskDinoSetLoss.Shares(network, parts.Select(Common.MaskDinoSetLoss.Batched).ToList(), _options.NumClasses,
            _options.IgnoreIndex, Common.MaskDinoLossWeights.Uninext, ClassPrompts, ClassTokens, () => IsTrainingMode, BeginObjectiveEvaluation);
    }

    /// <inheritdoc/>
    TrainingObjectiveKind AiDotNet.Interfaces.ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    /// <inheritdoc/>
    Tensor<T> AiDotNet.Interfaces.ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <summary>The objective a training step minimizes: the set-prediction loss, or the configured loss when one was given.</summary>
    T AiDotNet.Interfaces.ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        if (!_usesSetPredictionLoss || _network is null || !_useNativeMode) return EvaluateTrainingObjective(input, target);
        return EvaluateOwnObjectiveOutsideStep(() => SetPredictionLoss(input, target));
    }

    /// <summary>
    /// Resolves the lazy layers through one real forward: the network is not a sequential layer chain. A ResNet backbone
    /// sizes every weight by channel count, so it is probed at 64x64; a Swin backbone's token grid is fixed at construction.
    /// </summary>
    protected override void ResolveLazyLayerShapes()
    {
        if (_lazyShapesResolved) return;
        if (_network is null) { base.ResolveLazyLayerShapes(); return; }
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        // Supplied layers were measured at the model's size, which decides the map each stride reads.
        bool resnet = _configuration.Pixel.Backbone.Kind == Common.MultiScaleBackboneKind.ResNet
            && Architecture.Layers is not { Count: > 0 };
        int probeHeight = resnet ? Math.Min(_height, 64) : _height, probeWidth = resnet ? Math.Min(_width, 64) : _width;
        using (InferenceMode.Enter())
        {
            _network.Forward(new Tensor<T>(new[] { 1, _channels, probeHeight, probeWidth }), prompts: ClassPrompts(1), layout: ClassTokens(1));
        }

        _lazyShapesResolved = true;
    }

    /// <summary>Registers the deformable encoder and decoder layers, which are parameter modules rather than layers.</summary>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent("maskdino-deformable-layers", new DelegatingCvParameterModule<T>(DeformableModules));
    }

    private IEnumerable<AiDotNet.Interfaces.IParameterSource<T>?> DeformableModules()
        => _network is null ? Enumerable.Empty<AiDotNet.Interfaces.IParameterSource<T>?>() : _network.ParameterModules();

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
    /// Initializes the encoder and decoder layers for UNINEXT.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In native mode, builds the backbone encoder and query-based decoder.
    /// In ONNX mode, no layers are created.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (_configuration is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        Common.IMultiScaleBackbone<T>? supplied = null;
        if (Architecture.Layers is { Count: > 0 })
        {
            if (Layers.Count == 0) Layers.AddRange(Architecture.Layers);
            if (!SuppliesBackbone(_options.CustomLayerRole))
            {
                _encoderLayerEnd = Architecture.Layers.Count;
                return;
            }

            supplied = SuppliedBackbone();
        }

        if (supplied is null && _options.ModelSize == UNINEXTModelSize.ViTHuge && _options.ArchitectureOverride is null)
            throw new NotSupportedException(
                "UNINEXT's ViT-H backbone (a ViTDet simple feature pyramid over a plain ViT) is not available in this library; " +
                "use R50 or SwinLarge, supply the backbone through Architecture.Layers with UNINEXTOptions.CustomLayerRole = CustomLayerRole.Backbone, or load an ONNX model.");
        var layers = new List<LayerBase<T>>();
        var random = _trainingRandom = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42);
        _network = new Common.MaskDinoNetwork<T>(Engine, layers, _configuration, random, suppliedBackbone: supplied);
        Layers.AddRange(layers);
        _encoderLayerEnd = Layers.Count;
        var names = _options.ClassNames ?? Enumerable.Range(0, _numClasses).Select(i => $"class {i}").ToArray();
        if (names.Length != _numClasses)
            throw new ArgumentException($"ClassNames has {names.Length} names but NumClasses is {_numClasses}.");
        _promptClassNames = names.ToArray();
        int textDim = _configuration.Uninext?.TextDim ?? BertBaseWidth;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            if (_textEncoder is AiDotNet.VisionLanguage.Encoders.BertTextEncoder<T> bertEncoder)
            {
                // FREEZE_TEXT_ENCODER = False: the model trains its own copy of BERT, re-encoding the caption every step.
                var bertLayers = new List<LayerBase<T>>();
                _bert = bertEncoder.CreateNetwork(Engine, bertLayers);
                Layers.AddRange(bertLayers);
                (_captionIds, _captionValid) = bertEncoder.Tokenize(string.Join(". ", names));
                _classMask = TokenMask(_captionValid);
                _classMap = CaptionClassMap(_captionIds.Length, _captionValid.Count(v => v), names, bertEncoder.ContentTokenCount);
                _classPrompts = EncodeCaption();
            }
            else if (_textEncoder is ITokenTextEncoder<T> tokenEncoder)
            {
                (_classPrompts, _classMask, _classMap) = ClassCaption(tokenEncoder, names);
            }
            else if (_textEncoder is not null)
            {
                _classPrompts = Common.TextEmbeddingClassifier.Encode(_textEncoder, names);
            }
            else
            {
                // Without a text encoder the class prompts are a fixed orthogonal set (as OMG-Seg's and ODISE's fallback).
                var table = OMGSegNetwork<T>.FixedClassEmbeddings(_numClasses, textDim, random);
                _classPrompts = Engine.TensorTranspose(Engine.TensorSlice(table, new[] { 0, 0 }, new[] { textDim, _numClasses }));
            }
        }
    }

    /// <summary>The class prompts are model state: a text encoder's output is not re-derivable without the encoder.</summary>
    /// <remarks>The prompts are saved with the class names they encode, and a restore into a model with other class names
    /// (a different list, order or spelling) is refused before any prompt is installed: the token mask and class map are
    /// re-derived from this model's names, and the prompts are matched to classes by index, so pairing them with another
    /// class list would assign predictions to the wrong classes.</remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // Layout 1 saves the class names beside the class prompts. A checkpoint without the entry predates them, so its
        // prompts cannot be matched to this model's classes: it is refused before anything is installed rather than
        // pairing its prompts with whatever class list this instance has.
        state.DeclareLayoutVersion(PromptLayoutEntry, PromptLayoutVersion, _ => { });
        state.RefuseLayoutsBelow(PromptLayoutEntry, PromptLayoutVersion, saved =>
            $"This UNINEXT file was saved without the class names of its class prompts (prompt layout version {saved}; this " +
            $"release reads layout {PromptLayoutVersion}), so its prompts cannot be matched to this model's classes. Build the " +
            "model with its class names and text encoder, train it with this release (or load the weights it was trained " +
            "from), and save it again.");
        state.DeclareByteVector("UNINEXT.ClassNames",
            () => _promptClassNames is null ? null : new Vector<byte>(ClassNamesSignature(_promptClassNames)),
            value =>
            {
                if (value is null) return;
                var current = _promptClassNames is null ? null : ClassNamesSignature(_promptClassNames);
                if (current is null || !value.ToArray().SequenceEqual(current))
                    throw new InvalidOperationException(
                        $"The saved class prompts encode the classes [{string.Join(", ", ClassNames(value.ToArray()))}], but this model's classes are " +
                        $"[{string.Join(", ", _promptClassNames ?? Array.Empty<string>())}]. Build the model with the saved class names to restore it.");
            });
        state.DeclareDoubleVector("UNINEXT.ClassPrompts",
            () => _classPrompts is null ? null : new Vector<double>(_classPrompts.Cast<double>().ToArray()),
            value =>
            {
                if (value is null) return;
                // Fitted state: owned storage, never arena scratch.
                using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
                var prompts = _classPrompts ?? throw new InvalidOperationException("The saved model has class prompts but this instance has no native network.");
                if (value.Length != prompts.Length)
                    throw new InvalidOperationException($"The saved class prompts hold {value.Length} values; this network needs {prompts.Length}.");
                _classPrompts = new Tensor<double>(value.ToArray(), prompts.Shape.ToArray()).Cast<T>();
            });
    }

    private const string PromptLayoutEntry = "UNINEXT.$promptLayout";

    private const int PromptLayoutVersion = 1;

    /// <summary>The class names as UTF-8 bytes, each preceded by its byte length (4 bytes, little-endian).</summary>
    private static byte[] ClassNamesSignature(string[] names)
    {
        var bytes = new List<byte>();
        foreach (var name in names)
        {
            var encoded = System.Text.Encoding.UTF8.GetBytes(name);
            bytes.AddRange(BitConverter.GetBytes(encoded.Length));
            bytes.AddRange(encoded);
        }
        return bytes.ToArray();
    }

    /// <summary>The class names a <see cref="ClassNamesSignature"/> holds.</summary>
    private static List<string> ClassNames(byte[] signature)
    {
        var names = new List<string>();
        for (int i = 0; i + 4 <= signature.Length;)
        {
            int length = BitConverter.ToInt32(signature, i);
            i += 4;
            if (length < 0 || i + length > signature.Length) break;
            names.Add(System.Text.Encoding.UTF8.GetString(signature, i, length));
            i += length;
        }
        return names;
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Collects metadata describing this UNINEXT model's configuration.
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
                { "ModelName", "UNINEXT" }, { "InputHeight", _height }, { "InputWidth", _width },
                { "InputChannels", _channels }, { "NumClasses", _numClasses },
                { "NumQueries", _numQueries }, { "ModelSize", _modelSize.ToString() },
                { "DecoderDim", _configuration.Dim }, { "UseNativeMode", _useNativeMode },
                { "NumLayers", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    // Dispose is inherited: SegmentationModelBase already disposes _onnxSession and sets _disposed,
    // and UNINEXT owns no further unmanaged resources.

    #endregion

    #region IPanopticSegmentation Implementation

    // NumClasses, InputHeight, InputWidth, IsOnnxMode, Segment, NumStuffClasses and NumThingClasses
    // are all supplied by SegmentationModelBase / PanopticSegmentationBase.

    /// <inheritdoc/>
    public override PanopticSegmentationResult<T> SegmentPanoptic(Tensor<T> image)
        => SegmentPanopticFromSemanticPrediction(image);

    #endregion
}
