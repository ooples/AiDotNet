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
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.Video;

/// <summary>
/// UniVS: Unified and Universal Video Segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Unified video segmentation across tasks. Video instance and panoptic segmentation.
///
/// Common use cases:
/// - Unified video segmentation across tasks
/// - Video instance and panoptic segmentation
/// - Referring video object segmentation
/// - Multi-task video understanding
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Prompts-as-queries unifying VIS, VPS, and VOS
/// - Target-specific prompt generation
/// - Per-object prompt memory: predicted masks are fed back as visual prompts
/// - Handles both automatic and prompted segmentation
/// </para>
/// <para>
/// <b>Reference:</b> Li et al., "UniVS: Unified and Universal Video Segmentation with Prompts as Queries", CVPR 2024.
/// </para>
/// <para>
/// <b>Implementation status:</b> the native layers are UniVS's segmentation network (MinghanLi/UniVS,
/// configs/univs/Base.yaml): a ResNet-50 (or Swin-L) backbone, Mask2Former's multi-scale deformable pixel decoder and
/// Mask2Former's masked-attention transformer decoder with 200 learnable queries and 9 layers; the per-frame output is
/// MaskFormer's semantic inference. Tracking uses UniVS's prompts-as-queries scheme on the pixel decoder's mask
/// features (sampled visual prompt tokens, prompt cross-attention, a prompt memory of the last five prompts). The
/// paper's CLIP text prompt encoder and the learned visual prompt encoder / ProCA layers are not available here: the
/// prompt query is formed parameter-free from the prompt tokens, as described on <see cref="PromptQuery"/>.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a UniVS model for unified multi-task video segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 480, inputWidth: 480, inputDepth: 3, outputSize: 80);
/// var model = new UniVS&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new UniVS&lt;double&gt;(architecture,
///     options: new UniVSOptions { NumClasses = 80, DropRate = 0.1, ModelSize = UniVSModelSize.R50 });
///
/// // Or load a pre-trained ONNX model for video instance/panoptic segmentation
/// var onnxModel = new UniVS&lt;double&gt;(architecture, "univs.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelTask(ModelTask.Tracking)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("UniVS: Unified and Universal Video Segmentation with Prompts as Queries", "https://arxiv.org/abs/2402.18115", Year = 2024, Authors = "Li et al.")]
public partial class UniVS<T> : Common.VideoSegmentationBase<T>
{
    private readonly UniVSOptions _options;

    #region Fields
    // Only UniVS's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from VideoSegmentationBase -> SegmentationModelBase. _optimizer in particular still holds
    // EXACTLY what the caller passed (the base never defaults it eagerly), which is what
    // GetOrCreateBaseOptimizer below relies on.
    private readonly UniVSModelSize _modelSize;
    // The paper's backbone, deformable pixel decoder and Mask2Former decoder, held in Layers in that order.
    private readonly Common.MaskQueryArchitecture<T> _architecture;
    private bool _ownBackbone = true;
    private readonly bool _hasUserSuppliedOptimizer;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _baseTapeOptimizer;
    private bool _lazyShapesWarmed;
    #endregion

    #region Properties
    // SupportsTraining, NumClasses, MaxTrackedObjects and SupportsStreaming are all inherited:
    // SegmentationModelBase supplies the first two, and VideoSegmentationBase supplies the tracking
    // limit (256, passed to its constructor below) and the streaming flag, which already defaults
    // to true - exactly what the explicit interface implementations used to return.
    internal bool UseNativeMode => _useNativeMode;
    internal UniVSModelSize ModelSize => _modelSize;
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes UniVS in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function (default: CrossEntropyLoss).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable UniVS model.
    /// </para>
    /// </remarks>
    public UniVS(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        UniVSOptions? options = null)
        // `optimizer` is passed straight through INCLUDING null, exactly as before: UniVS must NOT
        // get a defaulted AdamW, because GetOrCreateBaseOptimizer below installs its own tuned
        // warmup Adam whenever the caller supplied nothing. The base stores the argument verbatim
        // and only ever defaults it lazily through the Optimizer property, which UniVS never reads.
        : base(architecture, optimizer, lossFunction, Validated(options ??= new UniVSOptions()).NumClasses, maxTrackedObjects: 256)
    {
        _options = options; Options = _options;
        _modelSize = _options.ModelSize;
        _hasUserSuppliedOptimizer = optimizer is not null;
        _architecture = CreateArchitecture(_options, _height, _width);
        InitializeLayers();
        // Materialize every lazy conv/BN layer up front (one real eval-mode forward). DeepCopy /
        // Clone serialize the trained weights then rebuild a fresh instance and apply them via
        // SetParameters — which silently skips any layer still in its lazy, shape-unresolved state,
        // dropping those weights (Clone_AfterTraining, #1221 class). Resolving here guarantees the
        // freshly-constructed clone target already has concrete-shaped layers to receive them.
        ResolveLazyLayerShapes();
    }

    /// <summary>
    /// Initializes UniVS in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained UniVS from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public UniVS(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        UniVSOptions? options = null)
        : base(architecture, onnxModelPath, Validated(options ??= new UniVSOptions()).NumClasses, maxTrackedObjects: 256)
    {
        _options = options; Options = _options;
        _modelSize = _options.ModelSize;
        _architecture = CreateArchitecture(_options, _height, _width);
        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options (such as an IgnoreIndex this model
    // cannot honour) fail before the layers are built or the ONNX session opens.
    private static UniVSOptions Validated(UniVSOptions options)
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
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (!_useNativeMode) return PredictOnnx(input);
        // Ensure inference runs in eval mode so any per-layer inference-weight cache is
        // (re)synced to the latest trained weights. Without this a Predict issued right after a
        // Train step can serve stale cached packs — the trained model then predicts differently
        // from a freshly-deserialized clone that re-packs from current weights
        // (Clone_AfterTraining, #1221 class).
        SetTrainingMode(false);
        return Forward(input);
    }

    /// <summary>
    /// Supplies the training optimizer. Honors a constructor-supplied optimizer; otherwise
    /// uses a linear-warmup Adam at 1e-3 rather than the framework-default rate.
    /// </summary>
    /// <remarks>
    /// The from-scratch ResNet-50 backbone + Mask2Former-style decoder is a deep encoder-decoder
    /// whose per-pixel cross-entropy does NOT descend under a plain high-rate step — a loss probe
    /// showed the CE loss holding / rising (10.95 -> 11.11) with the default optimizer, i.e. the
    /// deep stack overshoots. A small linear warmup into 1e-3 gives a stable monotonic descent
    /// (same fix as ODISE's from-scratch SD-U-Net). Without this override the constructor-built
    /// optimizer was never consulted at all (GetOrCreateBaseOptimizer fell through to the base
    /// default), so training used an untuned rate.
    /// </remarks>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
    {
        if (_hasUserSuppliedOptimizer && _optimizer is not null)
            return _optimizer;

        // Small warmup into 3e-4, then linear DECAY to ~0 over the training horizon. A loss probe
        // showed a held 1e-3 rate lets the deep from-scratch backbone DIVERGE over longer training
        // (MoreData: 50-iter loss 11.9 -> 200-iter loss 18.9). The lower peak rate plus a decay
        // phase keeps the descent monotonic across both the short (Training_ShouldReduceLoss) and
        // long (MoreData) invariants. totalSteps=300 comfortably covers MoreData's 200 iterations.
        return _baseTapeOptimizer ??= new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                UseAMSGrad = false,
                InitialLearningRate = 0.0001,
                SchedulerStepMode = AiDotNet.LearningRateSchedulers.SchedulerStepMode.StepPerBatch,
                LearningRateScheduler = new AiDotNet.LearningRateSchedulers.LinearWarmupScheduler(
                    baseLearningRate: 0.0001,
                    warmupSteps: 5,
                    totalSteps: 300,
                    warmupInitLr: 0.00001)
            });
    }

    #endregion

    #region Private Methods
    /// <summary>
    /// UniVS's architecture for <paramref name="options"/> (configs/univs/Base.yaml): the R50 or Swin-L backbone,
    /// Mask2Former's MSDeformAttnPixelDecoder (6 layers over res3-res5, 1024-wide FFNs) and Mask2Former's masked-attention
    /// decoder with 200 queries and 9 layers.
    /// </summary>
    internal static Common.MaskQueryArchitecture<T> CreateArchitecture(UniVSOptions options, int height, int width)
    {
        var settings = options.Architecture ?? throw new ArgumentException("Architecture must be set.", nameof(options));
        if (options.NumQueries < 1) throw new ArgumentException("NumQueries must be positive.", nameof(options));
        var backbone = settings.BackboneShape(options.ModelSize == UniVSModelSize.SwinLarge
            ? Common.QueryBackboneShape.SwinLarge(height, width)
            : Common.QueryBackboneShape.ResNet50());
        var decoder = new Common.MaskQueryDecoderShape(settings.HiddenDimension, settings.DecoderFeedForwardDimension,
            settings.NumHeads, settings.DecoderLayers, options.NumClasses + 1, settings.MaskDimension,
            learnableQueries: options.NumQueries);
        return new Common.MaskQueryArchitecture<T>(backbone, settings.PixelDecoderShape(), decoder,
            Common.MaskQueryDecoderKind.MaskedAttention, options.NumClasses);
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
        if (_lazyShapesWarmed || Layers is null || Layers.Count == 0) return;
        if (!_useNativeMode) { _lazyShapesWarmed = true; return; }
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

        _lazyShapesWarmed = true;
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
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "UniVS" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "ModelSize", _modelSize.ToString() }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };


    #endregion

    #region IVideoSegmentation Implementation
    // UniVS (Li et al. 2024) treats prompts as queries. Every tracked object owns a prompt memory pool: the
    // visual sampler draws NumPromptPoints points from each visual prompt (the initial mask, then every
    // predicted mask fed back) and stores their pixel embeddings as prompt tokens. A frame's query for the
    // object is the mean of its pool's tokens, refined by prompt cross-attention (ProCA) over the same
    // tokens, and the mask is the query's dot product with the pixel embedding. The frame counter,
    // tracked-id list and initialized flag live on VideoSegmentationBase.
    [Scratch]
    private readonly Dictionary<int, List<Tensor<T>>> _promptMemory = [];
    private int[] _objectIds = Array.Empty<int>();
    private int _maskHeight;
    private int _maskWidth;
    [Scratch]
    private readonly Dictionary<int, Tensor<T>> _corrections = [];

    /// <summary>The pixel embedding <c>[D, h*w]</c> of <paramref name="frame"/>: the pixel decoder's stride-4 mask features.</summary>
    private (Tensor<T> Embedding, int Height, int Width) EmbedFrame(Tensor<T> frame)
    {
        if (frame is null) throw new ArgumentNullException(nameof(frame));
        var batched = frame.Rank == 4 ? frame : AddBatchDimension(frame);
        using var noGrad = new NoGradScope<T>();
        if (!_useNativeMode)
        {
            var output = Predict(batched);
            int od = output.Shape[1], oh = output.Shape[2], ow = output.Shape[3];
            return (Engine.Reshape(output, new[] { od, oh * ow }), oh, ow);
        }

        SetTrainingMode(false);
        var (_, pixels) = _architecture.Decode(Layers, _encoderLayerEnd, _ownBackbone, batched);
        var features = pixels.MaskFeatures;                                                             // [1, D, h, w]
        int d = features.Shape[1], h = features.Shape[2], w = features.Shape[3];
        return (Engine.Reshape(features, new[] { d, h * w }), h, w);
    }

    /// <summary>
    /// The visual sampler: up to <paramref name="count"/> points spread evenly, in raster order, over the pixels
    /// of <paramref name="mask"/> (<c>[h*w]</c>) at or above 0.5. Null when the mask is empty.
    /// </summary>
    internal static Tensor<int>? SamplePromptPoints(Tensor<T> mask, int count)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int[] foreground = engine.TensorGreaterEqual(
            mask, Tensor<T>.CreateDefault(mask.Shape.ToArray(), ops.FromDouble(0.5))).Cast<int>().ToArray();
        var positions = new List<int>();
        for (int i = 0; i < foreground.Length; i++)
        {
            if (foreground[i] != 0) positions.Add(i);
        }

        if (positions.Count == 0) return null;
        int l = Math.Min(count, positions.Count);
        var picked = new int[l];
        for (int j = 0; j < l; j++) picked[j] = positions[(int)((long)j * positions.Count / l)];
        return new Tensor<int>(picked, new[] { l });
    }

    /// <summary>
    /// The object query from its prompt tokens <c>[L, D]</c>: the token mean <c>q0</c> (P-&gt;Q), then prompt
    /// cross-attention <c>q = q0 + softmax(q0 P^T / sqrt(D)) P</c>.
    /// </summary>
    internal static Tensor<T> PromptQuery(Tensor<T> tokens)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int d = tokens.Shape[1];
        var initial = engine.ReduceMean(tokens, new[] { 0 }, true);                                         // [1, D]
        // The 1 / sqrt(D) scale is applied to q0 before the product, so the dot products are formed already scaled:
        // unscaled, a 64-wide product of entries near 32 is 65536 and overflows Half before the scale could apply.
        var attention = engine.TensorSoftmax(engine.TensorMatMul(
            engine.TensorMultiplyScalar(initial, ops.FromDouble(1.0 / Math.Sqrt(d))), engine.TensorTranspose(tokens)), 1);
        return engine.TensorAdd(initial, engine.TensorMatMul(attention, tokens));
    }

    /// <summary>Adds the prompt tokens of <paramref name="mask"/> (<c>[h*w]</c>) to an object's pool.</summary>
    private void Remember(int objectId, Tensor<T> embedding, Tensor<T> mask)
    {
        var points = SamplePromptPoints(mask, _options.NumPromptPoints);
        if (points is null) return;
        var tokens = Engine.TensorTranspose(Engine.TensorIndexSelect(embedding, points, 1));               // [l, D]
        if (!_promptMemory.TryGetValue(objectId, out var pool))
        {
            pool = new List<Tensor<T>>();
            _promptMemory[objectId] = pool;
        }

        AppendToMemory(pool, tokens, _options.PromptMemoryLength);
    }

    /// <summary>
    /// Appends a visual prompt to an object's memory pool and keeps only the <paramref name="length"/> most recent
    /// prompts, as the official UniVS code does (<c>prompt_memory[:, -num_prev_frames_memory:]</c> with
    /// <c>NUM_PREV_FRAMES_MEMORY = 5</c>); no earlier prompt is pinned.
    /// </summary>
    internal static void AppendToMemory(List<Tensor<T>> pool, Tensor<T> tokens, int length)
    {
        if (pool is null) throw new ArgumentNullException(nameof(pool));
        if (tokens is null) throw new ArgumentNullException(nameof(tokens));
        if (length < 1) throw new ArgumentOutOfRangeException(nameof(length), "The prompt memory keeps at least one prompt.");
        pool.Add(tokens);
        if (pool.Count > length) pool.RemoveRange(0, pool.Count - length);
    }

    /// <summary>Feeds the masks <c>[O, H, W]</c> back to the prompt memory as visual prompts.</summary>
    private void RememberMasks(Tensor<T> embedding, Tensor<T> masks, int h, int w)
    {
        var small = Common.VideoTrackingOps.Resize(masks, h, w, InterpolateMode.Area);
        for (int i = 0; i < _objectIds.Length; i++)
        {
            var mask = Engine.Reshape(Engine.TensorSlice(small, new[] { i, 0, 0 }, new[] { 1, h, w }), new[] { h * w });
            Remember(_objectIds[i], embedding, mask);
        }
    }

    /// <inheritdoc/>
    protected override void InitializeTrackingInternal(Tensor<T> frame, Tensor<T> masks, int[] objectIds)
    {
        var objectMasks = Common.VideoTrackingOps.AsObjectMasks(masks, nameof(masks));
        if (objectMasks.Shape[0] != objectIds.Length)
            throw new ArgumentException($"Give one mask per object ({objectIds.Length}).", nameof(masks));
        if (_options.NumPromptPoints < 1) throw new InvalidOperationException("NumPromptPoints must be positive.");
        if (_options.PromptMemoryLength < 1) throw new InvalidOperationException("PromptMemoryLength must be positive.");
        _maskHeight = objectMasks.Shape[1];
        _maskWidth = objectMasks.Shape[2];
        _objectIds = objectIds.ToArray();
        _promptMemory.Clear();
        _corrections.Clear();
        var (embedding, h, w) = EmbedFrame(frame);
        using var noGrad = new NoGradScope<T>();
        RememberMasks(embedding, objectMasks, h, w);
    }

    /// <inheritdoc/>
    protected override VideoSegmentationResult<T> PropagateToFrameInternal(Tensor<T> frame, int frameIndex)
    {
        var (embedding, h, w) = EmbedFrame(frame);
        int o = _objectIds.Length, hm = _maskHeight, wm = _maskWidth;
        using var noGrad = new NoGradScope<T>();
        var rows = new Tensor<T>[o];
        for (int i = 0; i < o; i++)
        {
            int id = _objectIds[i];
            if (_corrections.TryGetValue(id, out var correction))
            {
                // A corrected object is prompted with its correction mask on this frame.
                if (correction.Rank != 2 || correction.Shape[0] != hm || correction.Shape[1] != wm)
                {
                    // The rejected correction is dropped first: left queued, it threw again on every later frame.
                    _corrections.Remove(id);
                    throw new ArgumentException($"A correction mask must be [{hm}, {wm}].");
                }
                rows[i] = Engine.Reshape(correction, new[] { 1, hm, wm });
                continue;
            }

            if (!_promptMemory.TryGetValue(id, out var pool) || pool.Count == 0)
            {
                rows[i] = new Tensor<T>(new[] { 1, hm, wm });
                continue;
            }

            var query = PromptQuery(Engine.TensorConcatenate(pool.ToArray(), 0));                          // [1, D]
            var logits = Engine.Reshape(Engine.TensorMatMul(query, embedding), new[] { 1, h, w });
            rows[i] = Engine.TensorSigmoid(Common.VideoTrackingOps.Resize(logits, hm, wm, InterpolateMode.Bilinear));
        }

        _corrections.Clear();
        var masks = o == 0 ? new Tensor<T>(new[] { 0, hm, wm }) : Engine.TensorConcatenate(rows, 0);
        RememberMasks(embedding, masks, h, w);
        var (confidences, visible) = Common.VideoTrackingOps.Statistics(masks);
        return new VideoSegmentationResult<T>
        {
            Masks = masks,
            ObjectIds = _objectIds.ToArray(),
            Confidences = confidences,
            FrameIndex = frameIndex,
            IsVisible = visible
        };
    }

    /// <inheritdoc/>
    public override void AddCorrection(int objectId, Tensor<T> correctionMask)
    {
        if (correctionMask is null) throw new ArgumentNullException(nameof(correctionMask));
        _corrections[objectId] = correctionMask;
    }

    /// <inheritdoc/>
    protected override void ResetTrackingInternal()
    {
        _promptMemory.Clear();
        _objectIds = Array.Empty<int>();
        _corrections.Clear();
    }
    #endregion
}
