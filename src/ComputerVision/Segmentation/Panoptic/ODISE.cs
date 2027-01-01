using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Segmentation.Diffusion;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.VisionLanguage.Interfaces;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Panoptic;

/// <summary>
/// ODISE: Open-vocabulary DIffusion-based panoptic SEgmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Open-vocabulary panoptic segmentation. Segmenting novel categories not seen during training.
///
/// Common use cases:
/// - Open-vocabulary panoptic segmentation
/// - Segmenting novel categories not seen during training
/// - Creative content understanding
/// - Cross-domain scene parsing
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Leverages Stable Diffusion internal representations for segmentation
/// - Text-image discriminative model (CLIP) for category assignment
/// - Mask generator trained on diffusion features
/// - Zero-shot panoptic segmentation capability
/// </para>
/// <para>
/// <b>Architecture:</b> the network is ODISE's (NVlabs/ODISE <c>odise_with_label.py</c>), shared with
/// <see cref="ODISESegmentation{T}"/>: the frozen Stable Diffusion v1.3 (VAE and U-Net at timestep 0) as a feature
/// extractor conditioned by the implicit captioner, one GroupNorm bottleneck projection per tapped feature summed per
/// stride, Mask2Former's MSDeformAttn pixel decoder and 9-layer masked-attention decoder (100 queries), and the pooled
/// mask embedding classified against the projected CLIP text embeddings of the category names and a learned null
/// embedding (the diffusion classifier). At inference that prediction is fused with the frozen CLIP image encoder's
/// classification of every query's masked image (geometric mean, alpha 0.35 for in-vocabulary and beta 0.65 for novel
/// categories) and the queries are merged by Mask2Former's panoptic inference. Training uses Mask2Former's
/// set-prediction loss; only the projections, captioner, decoders and heads train (28.1M parameters). The default
/// options give the paper's configuration. Differences from the reference: the CLIP branch classifies the masked image
/// with the supplied image encoder rather than mask-pooling the captioner's dense CLIP features, plus those listed on
/// <see cref="ODISESegmentation{T}"/>.
/// </para>
/// <para>
/// <b>Reference:</b> Xu et al., "Open-Vocabulary Panoptic Segmentation with Text-to-Image Diffusion Models", CVPR 2023.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var clip = new OpenCLIP&lt;double&gt;(new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512));
/// // Create an ODISE model for open-vocabulary panoptic segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 133);
/// // textEncoder and clipImageEncoder are a frozen CLIP's two towers (for example an OpenCLIP model from
/// // AiDotNet.VisionLanguage.Encoders, which implements both ITextEncoder and IVisualEncoder).
/// var model = new ODISE&lt;double&gt;(architecture, clip, clip);
/// // Every tunable is set through the options object; these are the defaults (the paper's configuration):
/// var custom = new ODISE&lt;double&gt;(architecture, clip, clip,
///     options: new ODISEOptions { NumClasses = 133, NumQueries = 100, NumDecoderLayers = 9 });
///
/// // Or load a pre-trained ONNX model for diffusion-based segmentation
/// var onnxModel = new ODISE&lt;double&gt;(architecture, "odise.onnx", clip, clip, options: null);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Open-Vocabulary Panoptic Segmentation with Text-to-Image Diffusion Models", "https://arxiv.org/abs/2303.04803", Year = 2023, Authors = "Xu et al.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 0.0001, WeightDecay = 0.05,
                ReferenceBatchSize = 64,
                Schedule = LearningRateSchedulerType.MultiStep, DecayRate = 0.1,
                MilestoneFractions = [0.9, 0.9556],
                Source = "Xu et al. 2023, Training Details: AdamW at a learning rate of 0.0001 with weight decay 0.05 and batch size 64, the rate reduced by a factor of 10 at 81k and 86k of a 90k-iteration run, which is the 0.9 and 0.9556 declared here.")]
public partial class ODISE<T> : ODISESegmentation<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Does NOT downsample: the query masks are resized to the input resolution before the semantic scores are formed,
    /// so the inherited /32 law would be wrong by a factor of 32 on both spatial axes.
    /// </remarks>
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => SpatialStrideContract(inputRank, 1);

    private readonly ODISEOptions _options;
    // The frozen CLIP text encoder: the category names' embeddings for the diffusion classifier and the CLIP branch.
    private readonly ITextEncoder<T> _textEncoder;
    // The frozen CLIP image encoder of the discriminative branch (Sec. 3.6): it classifies every query's masked
    // image, and that prediction is fused with the diffusion classifier at inference.
    private readonly IVisualEncoder<T> _clipImageEncoder;
    private readonly string[] _classNames;
    private Tensor<T>? _closedSetText;

    /// <summary>
    /// Initializes ODISE in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="textEncoder">CLIP-style text encoder whose embeddings classify the masks.</param>
    /// <param name="clipImageEncoder">The frozen CLIP image encoder (same embedding space as
    /// <paramref name="textEncoder"/>) whose masked-image classification is fused with the diffusion classifier.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function. Default (null): Mask2Former's set-prediction loss with Hungarian
    /// matching (class cross-entropy, mask BCE and Dice), as ODISE trains; a supplied loss is applied to the
    /// per-pixel semantic scores instead.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable ODISE model.
    /// </para>
    /// </remarks>
    public ODISE(NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder,
        IVisualEncoder<T> clipImageEncoder,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        ODISEOptions? options = null)
        : base(architecture, textEncoder, optimizer, lossFunction,
            SegmentationOptions(options ??= new ODISEOptions(), architecture, textEncoder, clipImageEncoder),
            NetworkConfiguration(options, architecture, textEncoder), options.CustomLayerRole)
    {
        _options = options; Options = _options;
        _textEncoder = textEncoder;
        _clipImageEncoder = clipImageEncoder;
        _classNames = ClassNames(options);
    }

    /// <summary>
    /// Initializes ODISE in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file. The graph must emit the Mask2Former
    /// decoder's outputs for the closed-set classes, in order: the query mask logits <c>[B, N, H, W]</c> and the
    /// diffusion classifier's class logits <c>[B, N, K + 1]</c> (void last).</param>
    /// <param name="textEncoder">CLIP-style text encoder whose embeddings classify the masks.</param>
    /// <param name="clipImageEncoder">The frozen CLIP image encoder whose masked-image classification is fused
    /// with the diffusion classifier.</param>
    /// <param name="options">Model options, or null for the defaults. Only the native constructor carries optional
    /// parameters (RS0026: two new overloads may not both).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained ODISE from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public ODISE(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ITextEncoder<T> textEncoder,
        IVisualEncoder<T> clipImageEncoder,
        ODISEOptions? options)
        : base(architecture, onnxModelPath,
            SegmentationOptions(options ??= new ODISEOptions(), architecture, textEncoder, clipImageEncoder))
    {
        _options = options; Options = _options;
        _textEncoder = textEncoder;
        _clipImageEncoder = clipImageEncoder;
        _classNames = ClassNames(options);
    }

    /// <summary>
    /// CLIP's logit scale for the frozen image-side classifier: CLIP's learned <c>exp(logit_scale)</c> saturates at
    /// its clamp of 100 (Radford et al. 2021), the scale ODISE's CLIP head applies.
    /// </summary>
    internal const double ClipLogitScale = 100.0;

    /// <summary>
    /// The network configuration of <paramref name="options"/>: the paper's (Stable Diffusion v1.3, CLIP ViT-L/14-336
    /// captioner, 512-wide projections, Mask2Former) with the decoder options applied, or
    /// <see cref="ODISEOptions.ArchitectureOverride"/>; the text width is the text encoder's.
    /// </summary>
    internal static ODISEConfiguration NetworkConfiguration(ODISEOptions options, NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder)
    {
        int classes = options.NumClasses, textDim = textEncoder.TextEmbeddingDimension;
        if (options.ArchitectureOverride is { } custom)
            return custom with { TextDim = textDim, Decoder = custom.Decoder with { Classes = classes } };
        var paper = Configuration(SegmentationOptions(options), classes, textDim);
        return paper with
        {
            Temperature = options.Temperature,
            Decoder = paper.Decoder with { Heads = options.NumAttentionHeads },
        };
    }

    /// <summary>The shared network's options: ODISE's decoder settings on the paper's diffusion backbone.</summary>
    internal static ODISESegmentationOptions SegmentationOptions(ODISEOptions o)
    {
        var options = new ODISESegmentationOptions
        {
            NumClasses = o.NumClasses,
            Seed = o.Seed,
            DropRate = o.DropRate,
            MaxGradNorm = o.MaxGradNorm,
            IgnoreIndex = o.IgnoreIndex,
            ClassNames = o.ClassNames?.ToArray(),
            NumQueries = o.NumQueries,
            HiddenDimension = o.PixelEmbeddingDimension,
            DecoderLayers = o.NumDecoderLayers,
            DecoderFeedForwardDimension = o.FeedForwardDimension,
        };
        options.CopyMaxGradNormOriginFrom(o);
        return options;
    }

    /// <summary>Validates every option and encoder before any layer is built, then maps the options.</summary>
    private static ODISESegmentationOptions SegmentationOptions(ODISEOptions options, NeuralNetworkArchitecture<T> architecture,
        ITextEncoder<T> textEncoder, IVisualEncoder<T> clipImageEncoder)
    {
        if (architecture is null) throw new ArgumentNullException(nameof(architecture));
        if (textEncoder is null) throw new ArgumentNullException(nameof(textEncoder));
        if (clipImageEncoder is null) throw new ArgumentNullException(nameof(clipImageEncoder));
        options.Validate();
        if (options.CustomLayerRole is not (CustomLayerRole.Backbone or CustomLayerRole.WholeNetwork))
            throw new ArgumentException($"CustomLayerRole {(int)options.CustomLayerRole} is not defined.", nameof(options));
        if (options.NumQueries < 1) throw new ArgumentException("NumQueries must be positive.", nameof(options));
        if (options.PixelEmbeddingDimension < 1)
            throw new ArgumentException("PixelEmbeddingDimension must be positive.", nameof(options));
        if (options.NumDecoderLayers < 1) throw new ArgumentException("NumDecoderLayers must be positive.", nameof(options));
        if (options.NumAttentionHeads < 1 || options.PixelEmbeddingDimension % options.NumAttentionHeads != 0)
            throw new ArgumentException("NumAttentionHeads must divide PixelEmbeddingDimension.", nameof(options));
        if (options.FeedForwardDimension < 1)
            throw new ArgumentException("FeedForwardDimension must be positive.", nameof(options));
        if (!(options.Temperature > 0)) throw new ArgumentException("Temperature must be positive.", nameof(options));
        if (!(options.InVocabularyClipWeight >= 0 && options.InVocabularyClipWeight <= 1)
            || !(options.OutOfVocabularyClipWeight >= 0 && options.OutOfVocabularyClipWeight <= 1))
            throw new ArgumentException("The CLIP fusion weights must lie in [0, 1].", nameof(options));
        if (textEncoder.TextEmbeddingDimension < 1)
            throw new ArgumentException("The text encoder must declare a positive TextEmbeddingDimension.", nameof(textEncoder));
        ClassNames(options);
        if (clipImageEncoder.EmbeddingDimension != textEncoder.TextEmbeddingDimension)
            throw new ArgumentException(
                $"The CLIP image encoder embeds into {clipImageEncoder.EmbeddingDimension} dimensions but the text encoder into {textEncoder.TextEmbeddingDimension}; ODISE needs one CLIP space.",
                nameof(clipImageEncoder));
        if (clipImageEncoder.ImageChannels != architecture.InputDepth)
            throw new ArgumentException(
                $"The CLIP image encoder takes {clipImageEncoder.ImageChannels}-channel images but the model's input has {architecture.InputDepth}.",
                nameof(clipImageEncoder));
        if (clipImageEncoder.ImageSize < 1)
            throw new ArgumentException("The CLIP image encoder must declare a positive ImageSize.", nameof(clipImageEncoder));
        return SegmentationOptions(options);
    }

    private static string[] ClassNames(ODISEOptions options)
    {
        string[] names = options.ClassNames?.ToArray()
            ?? Enumerable.Range(0, options.NumClasses).Select(i => $"class {i}").ToArray();
        if (names.Length != options.NumClasses)
            throw new ArgumentException(
                $"ClassNames has {names.Length} names but NumClasses is {options.NumClasses}.", nameof(options));
        return names;
    }

    /// <summary>The L2-normalized text embeddings <c>[K, E]</c> of <paramref name="names"/> (the encoder is frozen).</summary>
    private Tensor<T> EncodeNames(IReadOnlyList<string> names)
    {
        using var noGrad = new NoGradScope<T>();
        return Common.TextEmbeddingClassifier.EncodeNormalized(_textEncoder, names);
    }

    /// <summary>
    /// The final decoder prediction for a batched input, its masks resized to the input resolution: the shared ODISE
    /// network's (classified against <paramref name="categories"/>, or the closed-set classes when null) or the ONNX
    /// graph's.
    /// </summary>
    private Common.Mask2FormerPrediction<T> FinalPrediction(Tensor<T> batched, Tensor<T>? categories)
    {
        Common.Mask2FormerPrediction<T> final;
        if (_useNativeMode)
        {
            var heads = Heads ?? throw new NotSupportedException(
                "The architecture's layers are the whole network (CustomLayerRole.WholeNetwork): they score a fixed set of classes and have no queries to classify by name.");
            var predictions = heads.Forward(batched, categories);
            final = predictions[predictions.Count - 1];
        }
        else
        {
            if (categories is not null)
                throw new NotSupportedException("An ONNX graph classifies only its closed-set classes; open-vocabulary names need the native model.");
            final = OnnxPrediction(batched);
        }

        int h = batched.Shape[2], w = batched.Shape[3];
        return new Common.Mask2FormerPrediction<T>(
            Common.Mask2FormerTransformerDecoder.ResizeMasks(final.MaskLogits, final.Height, final.Width, h, w), final.ClassLogits, h, w);
    }

    /// <summary>The decoder outputs read from the ONNX graph: mask logits and closed-set class logits.</summary>
    private Common.Mask2FormerPrediction<T> OnnxPrediction(Tensor<T> batched)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        var onnxInput = CvTensorOps<T>.ToOnnxFloat(batched);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "images";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) };
        using var results = _onnxSession.Run(inputs);
        var outputs = results.Select(result => CvTensorOps<T>.FromOnnxFloat(result.AsTensor<float>())).ToList();
        if (outputs.Count < 2)
            throw new InvalidOperationException(
                "An ODISE ONNX graph must emit the mask logits [B, N, H, W] and the class logits [B, N, K + 1].");
        var masks = outputs[0];
        var logits = outputs[1];
        if (masks.Rank != 4 || logits.Rank != 3 || logits.Shape[1] != masks.Shape[1] || logits.Shape[2] != _numClasses + 1)
            throw new InvalidOperationException(
                $"The ONNX outputs must be [B, N, H, W] mask logits and [B, N, {_numClasses + 1}] class logits.");
        int b = masks.Shape[0], n = masks.Shape[1], h = masks.Shape[2], w = masks.Shape[3];
        return new Common.Mask2FormerPrediction<T>(Engine.Reshape(masks, new[] { b, n, h * w }), logits, h, w);
    }

    /// <summary>
    /// The frozen CLIP image tower's embedding of every query's masked image, <c>[B, N, E]</c> (L2-normalized): the
    /// image (resized to the mask resolution) times the query's binary mask (<c>logit &gt; 0</c>), resized to the
    /// encoder's input size.
    /// </summary>
    internal Tensor<T> ClipQueryEmbeddings(Tensor<T> image, Tensor<T> maskLogits, int height, int width)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (maskLogits is null) throw new ArgumentNullException(nameof(maskLogits));
        var batched = image.Rank == 4 ? image : AddBatchDimension(image);
        int b = maskLogits.Shape[0], n = maskLogits.Shape[1], c = batched.Shape[1];
        int size = _clipImageEncoder.ImageSize, e = _clipImageEncoder.EmbeddingDimension;
        if (batched.Shape[0] != b) throw new ArgumentException("The image batch does not match the mask batch.", nameof(image));
        using var noGrad = new NoGradScope<T>();
        if (batched.Shape[2] != height || batched.Shape[3] != width)
            batched = Engine.Interpolate(batched, new[] { height, width }, InterpolateMode.Bilinear, false);
        var binary = Engine.TensorGreaterThan(maskLogits, NumOps.Zero);                              // [B, N, HW]
        var perImage = new Tensor<T>[b];
        for (int i = 0; i < b; i++)
        {
            var picture = Engine.TensorBroadcastTo(
                Engine.TensorSlice(batched, new[] { i, 0, 0, 0 }, new[] { 1, c, height, width }), new[] { n, c, height, width });
            var masks = Engine.TensorBroadcastTo(Engine.Reshape(
                Engine.TensorSlice(binary, new[] { i, 0, 0 }, new[] { 1, n, height * width }), new[] { n, 1, height, width }),
                new[] { n, c, height, width });
            var crops = Engine.Interpolate(Engine.TensorMultiply(picture, masks), new[] { size, size }, InterpolateMode.Bilinear, false);
            var rows = new Tensor<T>[n];
            for (int q = 0; q < n; q++)
            {
                var crop = Engine.Reshape(Engine.TensorSlice(crops, new[] { q, 0, 0, 0 }, new[] { 1, c, size, size }), new[] { c, size, size });
                var embedding = _clipImageEncoder.EncodeImage(crop);
                if (embedding.Length != e)
                    throw new InvalidOperationException(
                        $"The CLIP image encoder returned {embedding.Length} values for one image; it declares EmbeddingDimension {e}.");
                rows[q] = Engine.Reshape(embedding, new[] { 1, 1, e });
            }

            perImage[i] = Engine.TensorConcatenate(rows, 1);                                         // [1, N, E]
        }

        return Common.MaskClassificationOps.NormalizeAxis(Engine.TensorConcatenate(perImage, 0), 2);
    }

    /// <summary>
    /// ODISE's open-vocabulary classification of every query of a decoder prediction whose class logits
    /// <c>[B, N, K + 1]</c> are the diffusion classifier's over the categories of <paramref name="text"/> (void last).
    /// </summary>
    /// <param name="prediction">The decoder's prediction.</param>
    /// <param name="text">L2-normalized category embeddings <c>[K, E]</c>.</param>
    /// <param name="clipWeights">The CLIP fusion weight of each class (<see cref="ClipWeights"/>).</param>
    /// <param name="image">The input image; null skips the CLIP fusion (ODISE trains without it).</param>
    /// <returns>Mask logits <c>[B, N, HW]</c> and class probabilities <c>[B, N, K + 1]</c> (void last).</returns>
    /// <remarks>
    /// <para>
    /// The diffusion-branch prediction is the softmax of the class logits; the discriminative prediction is the frozen
    /// CLIP image encoder's classification of the query's masked image, <c>softmax_k(100 * cos(clip(x * m_n), t_k))</c>.
    /// They are fused by a geometric mean, <c>p_diffusion^(1 - w) * p_clip^w</c>, with <c>w = alpha</c> (0.35) for
    /// in-vocabulary classes and <c>w = beta</c> (0.65) for the rest, renormalized over the classes and scaled by
    /// <c>1 - p_void</c>, where <c>p_void</c> comes from the softmax over the diffusion and void logits (ODISE's
    /// <c>CategoryODISE</c> inference).
    /// </para>
    /// </remarks>
    internal (Tensor<T> MaskLogits, Tensor<T> ClassProbabilities) ClassifyQueries(
        Common.Mask2FormerPrediction<T> prediction, Tensor<T> text, Tensor<T> clipWeights, Tensor<T>? image)
    {
        if (prediction is null) throw new ArgumentNullException(nameof(prediction));
        var maskLogits = prediction.MaskLogits;
        var classLogits = prediction.ClassLogits;
        int b = classLogits.Shape[0], n = classLogits.Shape[1], k = text.Shape[0];
        if (classLogits.Shape[2] != k + 1)
            throw new ArgumentException($"The class logits cover {classLogits.Shape[2] - 1} categories, the text {k}.", nameof(text));
        var withVoid = Engine.TensorSoftmax(classLogits, 2);
        if (image is null) return (maskLogits, withVoid);

        var diffusionLogits = Engine.TensorSlice(classLogits, new[] { 0, 0, 0 }, new[] { b, n, k });
        var clipLogits = Engine.TensorMultiplyScalar(
            Engine.TensorMatMul(ClipQueryEmbeddings(image, maskLogits, prediction.Height, prediction.Width), Engine.TensorTranspose(text)),
            NumOps.FromDouble(ClipLogitScale));
        var voidProbability = Engine.TensorSlice(withVoid, new[] { 0, 0, k }, new[] { b, n, 1 });

        var shape = new[] { b, n, k };
        var clipExponent = Engine.TensorBroadcastTo(Engine.Reshape(clipWeights, new[] { 1, 1, k }), shape);
        // The geometric fusion p_d^(1-w) p_c^w, normalized over the names, formed in log space: two softmaxes that put
        // their mass on different names can each underflow to 0 elsewhere, making every product 0 and the
        // normalization 0 / 0. softmax((1-w) log p_d + w log p_c) is the same distribution and stays finite.
        var logFused = Engine.TensorAdd(
            Engine.TensorMultiply(Engine.TensorLogSoftmax(diffusionLogits, 2), Engine.ScalarMinusTensor(NumOps.One, clipExponent)),
            Engine.TensorMultiply(Engine.TensorLogSoftmax(clipLogits, 2), clipExponent));
        var normalized = Engine.TensorSoftmax(logFused, 2);
        var classProbabilities = Engine.TensorConcatenate(new[]
        {
            Engine.TensorMultiply(normalized, Engine.TensorBroadcastTo(Engine.ScalarMinusTensor(NumOps.One, voidProbability), shape)),
            voidProbability,
        }, 2);
        return (maskLogits, classProbabilities);
    }

    /// <summary>The CLIP fusion weight of each name: alpha for in-vocabulary names, beta otherwise.</summary>
    internal Tensor<T> ClipWeights(IReadOnlyList<string> names)
    {
        var seen = _options.InVocabularyClassNames is null
            ? null
            : new HashSet<string>(_options.InVocabularyClassNames, StringComparer.Ordinal);
        var flags = new bool[names.Count];
        for (int i = 0; i < flags.Length; i++) flags[i] = seen is null || seen.Contains(names[i]);
        var inVocabulary = Common.MaskClassificationOps.BoolTable<T>(flags);
        var alpha = NumOps.FromDouble(_options.InVocabularyClipWeight);
        var beta = NumOps.FromDouble(_options.OutOfVocabularyClipWeight);
        return Engine.TensorAdd(
            Engine.TensorMultiplyScalar(inVocabulary, alpha),
            Engine.TensorMultiplyScalar(Engine.ScalarMinusTensor(NumOps.One, inVocabulary), beta));
    }

    /// <summary>The optimizer Train steps: the one given to the constructor, else the paper recipe the
    /// [PaperOptimizer] attribute declares (AdamW, learning rate 1e-4, weight decay 0.05).</summary>
    /// <remarks>Kept only because the override shipped in the public API; it adds nothing to the base.</remarks>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer() => base.GetOrCreateBaseOptimizer();

    /// <summary>
    /// Runs a forward pass to produce per-pixel class probabilities.
    /// </summary>
    /// <param name="input">The input tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>Probability tensor in [0, 1] with the same spatial layout as input.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pass an image to get a per-pixel class probability map.
    /// </para>
    /// <para>
    /// The softmax over the class dimension of MaskFormer's semantic inference on the CLIP-fused query classification,
    /// identical in native and ONNX mode.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
        => Common.SegmentationTensorOps.SoftmaxAlongClassDim(Forward(input));

    /// <summary>
    /// MaskFormer semantic inference over the closed-set classes, as log scores <c>[B, K, H, W]</c> at the input
    /// resolution, with the CLIP image branch fused in (inference).
    /// </summary>
    protected override Tensor<T> Forward(Tensor<T> input) => SemanticForward(input, fuseClip: true);

    /// <summary>
    /// The semantic log scores from the diffusion classifier alone: the CLIP image branch joins only at inference, as
    /// in ODISE.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => SemanticForward(input, fuseClip: false);

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input) => Forward(input);

    /// <summary>The semantic log scores of <paramref name="input"/>, with or without the CLIP image branch.</summary>
    private Tensor<T> SemanticForward(Tensor<T> input, bool fuseClip)
    {
        // Supplied layers that are the whole network run as a plain chain.
        if (_useNativeMode && Heads is null) return base.Forward(input);
        bool hasBatch = input.Rank == 4; if (!hasBatch) input = AddBatchDimension(input);
        var final = FinalPrediction(input, null);
        _closedSetText ??= EncodeNames(_classNames);
        var (maskLogits, classProbabilities) = ClassifyQueries(final, _closedSetText, ClipWeights(_classNames), fuseClip ? input : null);
        int b = maskLogits.Shape[0], n = maskLogits.Shape[1];
        var withoutVoid = Engine.TensorSlice(classProbabilities, new[] { 0, 0, 0 }, new[] { b, n, _numClasses });
        var scores = Common.MaskClassificationOps.SemanticLogScores(
            withoutVoid, Engine.TensorSigmoid(maskLogits), final.Height, final.Width);
        if (!hasBatch) scores = RemoveBatchDimension(scores);
        return scores;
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
        AdditionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "ODISE" }, { "SegmentationType", "Panoptic" }, { "InputHeight", _height }, { "InputWidth", _width },
            { "NumClasses", _numClasses }, { "NumQueries", _options.NumQueries }, { "UseNativeMode", _useNativeMode },
            { "NumLayers", Layers.Count }
        },
        ModelDataProvider = () => SerializeForMetadata()
    };

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// Classifies the queries against the closed-set <see cref="ODISEOptions.ClassNames"/> (classes below
    /// <c>NumStuffClasses</c> are stuff) and merges them with Mask2Former's panoptic inference.
    /// </para>
    /// </remarks>
    public override PanopticSegmentationResult<T> SegmentPanoptic(Tensor<T> image)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (_useNativeMode && Heads is null) return SegmentPanopticFromSemanticPrediction(image);
        _closedSetText ??= EncodeNames(_classNames);
        var isThing = new bool[_numClasses];
        for (int c = NumStuffClasses; c < _numClasses; c++) isThing[c] = true;
        return SegmentPanopticCore(image, null, _closedSetText, ClipWeights(_classNames), isThing);
    }

    /// <summary>
    /// Open-vocabulary panoptic segmentation: segments <paramref name="image"/> into the given stuff and thing
    /// categories, which need not be the training classes.
    /// </summary>
    /// <param name="image">Image <c>[C, H, W]</c> or <c>[1, C, H, W]</c>.</param>
    /// <param name="stuffClassNames">Names of the stuff categories (class ids 0 .. S-1).</param>
    /// <param name="thingClassNames">Names of the thing categories (class ids S .. S+T-1).</param>
    /// <returns>The panoptic result; void pixels are <c>-1</c> in the semantic and panoptic maps.</returns>
    /// <remarks>
    /// <para>
    /// Each query's class distribution fuses the diffusion classifier (the pooled mask embedding against the projected
    /// text embeddings of the names) with the frozen CLIP image encoder's classification of the query's masked image
    /// per category: in-vocabulary names (<see cref="ODISEOptions.InVocabularyClassNames"/>) use alpha = 0.35, the rest
    /// beta = 0.65 (Xu et al. 2023). Needs the native model.
    /// </para>
    /// </remarks>
    public PanopticSegmentationResult<T> SegmentPanoptic(
        Tensor<T> image, IReadOnlyList<string> stuffClassNames, IReadOnlyList<string> thingClassNames)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (stuffClassNames is null) throw new ArgumentNullException(nameof(stuffClassNames));
        if (thingClassNames is null) throw new ArgumentNullException(nameof(thingClassNames));
        var names = stuffClassNames.Concat(thingClassNames).ToArray();
        if (names.Length == 0) throw new ArgumentException("At least one category name is required.", nameof(stuffClassNames));
        var isThing = new bool[names.Length];
        for (int c = stuffClassNames.Count; c < names.Length; c++) isThing[c] = true;
        var text = EncodeNames(names);
        return SegmentPanopticCore(image, text, text, ClipWeights(names), isThing);
    }

    private PanopticSegmentationResult<T> SegmentPanopticCore(Tensor<T> image, Tensor<T>? categories, Tensor<T> text,
        Tensor<T> clipWeights, bool[] isThing)
    {
        var batched = image.Rank == 4 ? image : AddBatchDimension(image);
        if (batched.Shape[0] != 1)
            throw new ArgumentException("SegmentPanoptic takes a single image.", nameof(image));
        var (final, maskLogits, classProbabilities) = RunInEvaluationMode(() =>
        {
            var prediction = FinalPrediction(batched, categories);
            var (logits, scores) = ClassifyQueries(prediction, text, clipWeights, batched);
            return (prediction, logits, scores);
        });
        int h = final.Height, w = final.Width, k = text.Shape[0], n = final.MaskLogits.Shape[1];
        var masks = Engine.Reshape(Engine.TensorSigmoid(maskLogits), new[] { n, h, w });
        var probabilities = Engine.Reshape(classProbabilities, new[] { n, k + 1 });
        return Common.MaskClassificationOps.MergeMask2Former(
            probabilities, masks, isThing, _options.ObjectMaskThreshold, _options.OverlapThreshold);
    }
}
