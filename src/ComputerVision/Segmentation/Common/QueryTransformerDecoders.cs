using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// One prediction of kMaX-DeepLab's decoder: class logits <c>[B, N, K + 1]</c> (void last), cluster logits
/// <c>[B, N, h * w]</c> and, in native mode, the L2-normalized pixel features <c>[B, D, h * w]</c> the cluster logits
/// were read from (the instance-discrimination loss uses them).
/// </summary>
internal sealed class KMaXPrediction<T>
{
    internal KMaXPrediction(Tensor<T> classLogits, Tensor<T> maskLogits, Tensor<T>? pixelFeatures, int height, int width)
    {
        ClassLogits = classLogits;
        MaskLogits = maskLogits;
        PixelFeatures = pixelFeatures;
        Height = height;
        Width = width;
    }

    internal Tensor<T> ClassLogits { get; }
    internal Tensor<T> MaskLogits { get; }
    internal Tensor<T>? PixelFeatures { get; }
    internal int Height { get; }
    internal int Width { get; }
}

/// <summary>
/// One prediction of the Mask2Former transformer decoder: mask logits <c>[B, N, h * w]</c> and either Mask2Former's
/// class logits <c>[B, N, K + 1]</c> (no-object last) or, in the text-space variant ODISE uses, the queries' class
/// embeddings <c>[B, N, E]</c> and their cosine similarity to the void (null) embedding <c>[B, N, 1]</c>.
/// </summary>
internal sealed class Mask2FormerPrediction<T>
{
    private readonly Tensor<T>? _classEmbeddings;
    private readonly Tensor<T>? _voidSimilarity;
    private readonly Tensor<T>? _classLogits;

    /// <summary>A text-space prediction (ODISE).</summary>
    internal Mask2FormerPrediction(Tensor<T> maskLogits, Tensor<T> classEmbeddings, Tensor<T> voidSimilarity, int height, int width)
    {
        MaskLogits = maskLogits;
        _classEmbeddings = classEmbeddings;
        _voidSimilarity = voidSimilarity;
        Height = height;
        Width = width;
    }

    /// <summary>A prediction of Mask2Former's linear class head: class logits <c>[B, N, K + 1]</c>.</summary>
    internal Mask2FormerPrediction(Tensor<T> maskLogits, Tensor<T> classLogits, int height, int width)
        : this(maskLogits, classLogits, null, height, width, linear: true)
    {
    }

    private Mask2FormerPrediction(Tensor<T> maskLogits, Tensor<T>? classLogits, Tensor<T>? queries, int height, int width, bool linear)
    {
        _ = linear;
        MaskLogits = maskLogits;
        _classLogits = classLogits;
        _queries = queries;
        Height = height;
        Width = width;
    }

    /// <summary>
    /// A prediction of a decoder without a class layer: the mask logits and the normalized queries <c>LN(X)</c>
    /// <c>[B, N, D]</c> a model-specific class head reads (OMG-Seg's mask-pooled CLIP-space classifier).
    /// </summary>
    internal static Mask2FormerPrediction<T> WithoutClassHead(Tensor<T> maskLogits, Tensor<T> queries, int height, int width)
        => new(maskLogits, null, queries, height, width, linear: true);

    /// <summary>The same masks with class logits <c>[B, N, K + 1]</c> from a model-specific class head.</summary>
    internal Mask2FormerPrediction<T> WithClassLogits(Tensor<T> classLogits)
        => new(MaskLogits, classLogits, _queries, Height, Width, linear: true);

    private readonly Tensor<T>? _queries;

    /// <summary>The normalized decoder output <c>LN(X)</c> <c>[B, N, D]</c> (decoders without a class layer only).</summary>
    internal Tensor<T> Queries => _queries ?? throw new InvalidOperationException("This prediction does not carry its queries.");

    internal Tensor<T> MaskLogits { get; }

    internal Tensor<T> ClassEmbeddings
        => _classEmbeddings ?? throw new InvalidOperationException("This prediction comes from the linear class head.");

    internal Tensor<T> VoidSimilarity
        => _voidSimilarity ?? throw new InvalidOperationException("This prediction comes from the linear class head.");

    internal Tensor<T> ClassLogits
        => _classLogits ?? throw new InvalidOperationException("This prediction comes from the text-space class head.");

    internal int Height { get; }
    internal int Width { get; }
}

/// <summary>
/// The layout of a Mask2Former transformer decoder (<c>MultiScaleMaskedTransformerDecoder</c>): its widths, depth, the
/// kind of class head and how many feature levels its masked cross-attention cycles through.
/// </summary>
/// <param name="Hidden">Query and memory width (<c>HIDDEN_DIM</c>, 256); the mask embedding has the same width.</param>
/// <param name="FeedForward">FFN width (<c>DIM_FEEDFORWARD</c>, 2048).</param>
/// <param name="Layers">Decoder layers (<c>DEC_LAYERS - 1</c>, 9).</param>
/// <param name="Heads">Attention heads (<c>NHEADS</c>, 8).</param>
/// <param name="Queries">Object queries (<c>NUM_OBJECT_QUERIES</c>, 100).</param>
/// <param name="ClassOutputs">Class-head outputs: <c>K + 1</c> for the linear head, the text width for the text-space head.</param>
/// <param name="TextSpace">ODISE's text-space class head (with a learnable null embedding) instead of the linear head.</param>
/// <param name="Levels">Feature levels the cross-attention cycles through (3); with more than one a level embedding is
/// added to each level's memory.</param>
/// <param name="LearnedQueryFeatures">Whether the initial query features are a learned table (<c>query_feat</c>);
/// OneFormer instead derives them from its task token and supplies them to <c>Run</c>.</param>
internal readonly record struct Mask2FormerDecoderSpec(
    int Hidden, int FeedForward, int Layers, int Heads, int Queries, int ClassOutputs,
    bool TextSpace, int Levels, bool LearnedQueryFeatures)
{
    internal int QueryFeaturesIndex => LearnedQueryFeatures ? 0 : -1;
    internal int QueryEmbedIndex => LearnedQueryFeatures ? 1 : 0;
    internal int NormIndex => QueryEmbedIndex + 1;
    /// <summary>Whether the decoder has a class layer (linear or text space); a decoder with <c>ClassOutputs</c> 0 and no
    /// text space leaves classification to the model (OMG-Seg).</summary>
    internal bool HasClassLayer => TextSpace || ClassOutputs > 0;
    internal int ClassIndex => HasClassLayer ? QueryEmbedIndex + 2 : -1;
    internal int MaskIndex => QueryEmbedIndex + (HasClassLayer ? 3 : 2);
    internal int NullIndex => TextSpace ? MaskIndex + 3 : -1;
    internal int LevelIndex => Levels > 1 ? MaskIndex + 3 + (TextSpace ? 1 : 0) : -1;

    /// <summary>Layers before the decoder layers.</summary>
    internal int HeadLayerCount => MaskIndex + 3 + (TextSpace ? 1 : 0) + (Levels > 1 ? 1 : 0);

    /// <summary>All the decoder's layers.</summary>
    internal int LayerCount => HeadLayerCount + Layers * Mask2FormerTransformerDecoder.BlockLayerCount;

    /// <summary>
    /// The decoder's parameter count, mirroring <see cref="Mask2FormerTransformerDecoder.CreateLayers{T}(Mask2FormerDecoderSpec)"/>:
    /// the query tables (<c>N x D</c> each), the decoder LayerNorm, the class head, the 3-layer mask MLP, the null or
    /// level embedding, and per layer two attentions (<c>4 (D^2 + D)</c> each), the FFN and three LayerNorms.
    /// </summary>
    internal long ParameterCount()
    {
        long d = Hidden, f = FeedForward;
        long total = (LearnedQueryFeatures ? 2L : 1L) * Queries * d + 2 * d + (HasClassLayer ? d * ClassOutputs + ClassOutputs : 0) + 3 * (d * d + d);
        if (TextSpace) total += ClassOutputs;
        if (Levels > 1) total += Levels * d;
        long layer = 2 * (4 * (d * d + d)) + (d * f + f) + (f * d + d) + 3 * (2 * d);
        return total + Layers * layer;
    }
}

/// <summary>The widths of kMaX-DeepLab's transformer decoder.</summary>
internal readonly struct KMaXDecoderShape
{
    /// <param name="pixelDim">Width of the pixel features and of the cluster mask kernels
    /// (<c>pixel_space_head.output_channels</c>, 128 in the reference).</param>
    /// <param name="queryDim">Width of the cluster centers (in_channel_query, 256).</param>
    /// <param name="heads">Self-attention heads (8).</param>
    /// <param name="feedForwardDim">Hidden width of the centers' FFN (2048).</param>
    /// <param name="classes">Class-head outputs, the classes plus void.</param>
    /// <param name="pixelHeadDim">Width of the pixel-space head's 1x1 convolution after its 5x5 depthwise convolution
    /// (<c>pixel_space_head.head_channels</c>, 256).</param>
    /// <param name="voidPriorProbability">The void probability the fixed class-logit bias gives an uninformative class
    /// head (deeplab2's <c>add_bias_towards_void</c>, <c>void_prior_prob=0.9</c>); must lie in (0, 1).</param>
    internal KMaXDecoderShape(int pixelDim, int queryDim, int heads, int feedForwardDim, int classes, int pixelHeadDim,
        double voidPriorProbability)
    {
        if (!(voidPriorProbability > 0 && voidPriorProbability < 1))
            throw new ArgumentOutOfRangeException(nameof(voidPriorProbability), "The void prior must lie in (0, 1).");
        if (classes < 2) throw new ArgumentOutOfRangeException(nameof(classes), "The class head needs a class and void.");
        VoidPriorProbability = voidPriorProbability;
        PixelDim = pixelDim;
        QueryDim = queryDim;
        Heads = heads;
        FeedForwardDim = feedForwardDim;
        Classes = classes;
        PixelHeadDim = pixelHeadDim;
    }

    internal int PixelDim { get; }
    internal int QueryDim { get; }
    internal int Heads { get; }
    internal int FeedForwardDim { get; }
    internal int Classes { get; }
    internal int PixelHeadDim { get; }
    internal double VoidPriorProbability { get; }

    /// <summary>
    /// The fixed bias added to the void (last) class logit, <c>log((C - 1) * p / (1 - p))</c> with <c>C</c> the
    /// class-head outputs (void included) and <c>p</c> the void prior: deeplab2 model/decoder/max_deeplab.py L91-L96
    /// at 64bc1c1a (<c>add_bias_towards_void</c>, applied at L343-L344) and the PyTorch port's
    /// kmax_transformer_decoder.py L49-L54 (applied at L108). With equal raw logits the softmax gives void exactly p.
    /// </summary>
    internal double VoidLogitBias => Math.Log((Classes - 1) * VoidPriorProbability / (1 - VoidPriorProbability));

    /// <summary>Key width: base_filters * key_expansion = 128 * 1, half the 256-wide bottleneck.</summary>
    internal int KeyDim => QueryDim / 2;

    /// <summary>Value width: base_filters * value_expansion = 128 * 2, the bottleneck width.</summary>
    internal int ValueDim => QueryDim;
}

/// <summary>
/// kMaX-DeepLab's transformer decoder (Yu et al. 2022, Sec. 3.2-3.3; the reference is deeplab2's kmax_deeplab and its
/// PyTorch port's <c>kMaXTransformerLayer</c> and <c>kMaXPredictor</c>), built from standard layers held in the model's
/// layer list so the model's parameter count, parameters and serialization cover them.
/// </summary>
/// <remarks>
/// <para>
/// Each stage runs, on the cluster centers <c>C</c> <c>[B, N, Dq]</c> and one pixel-feature scale <c>X</c>:
/// </para>
/// <list type="number">
/// <item>k-means cross-attention. The pixel features are projected to the bottleneck (<c>GELU(BN(W X))</c>); the
/// query projection <c>GELU(BN(W C))</c> gives the predictor's mask kernels and class logits; the predictor's key
/// projection <c>BN(W x)</c> is L2-normalized; the cluster logits are <c>BN_1(kernel . key)</c>. Every pixel is
/// assigned to its argmax cluster (a cluster-wise argmax, no gradient), the value projection <c>BN(W x)</c> is
/// summed into each cluster, and the output projection <c>BN(W BN(sum))</c> (zero-initialized scale) is added to
/// <c>C</c>.</item>
/// <item>Self-attention among the centers: a fused Q/K/V projection <c>BN(W q)</c> of the same query projection,
/// similarity <c>BN(q . k)</c> per head (no 1/sqrt(d) scale, as the reference), softmax, retrieved values
/// <c>GELU(BN(.))</c>, output projection <c>BN(W .)</c> (zero-initialized scale); <c>C = GELU(C + .)</c>.</item>
/// <item>FFN: <c>C = GELU(C + BN(W2 GELU(BN(W1 C))))</c> (the second scale zero-initialized).</item>
/// </list>
/// <para>
/// After the last stage the class and mask embedding projections (<c>GELU(BN(W C))</c>) feed a final predictor on
/// the finest pixel features. Every stage's prediction is returned so the loss can supervise each one (deep
/// supervision).
/// </para>
/// <para>
/// Each predictor's pixel-space head is deeplab2's <c>PanopticDeepLabSingleHead</c> with a depthwise-separable
/// convolution (the PyTorch port's <c>_pixel_space_head_conv0bnact</c>, <c>_pixel_space_head_conv1bnact</c> and
/// <c>_pixel_space_head_last_convbn</c>): a bias-free 5x5 depthwise convolution, BN and GELU on the predictor's input,
/// a bias-free 1x1 convolution to <see cref="KMaXDecoderShape.PixelHeadDim"/> (256), BN and GELU, then the biased 1x1
/// key projection to <see cref="KMaXDecoderShape.PixelDim"/> (128) and BN (<c>pixel_space_feature_batch_norm</c>),
/// L2-normalized.
/// </para>
/// </remarks>
internal static class KMaXTransformerDecoder
{
    /// <summary>Layers of one predictor: the pixel-space head (5x5 depthwise + BN, 1x1 + BN, key projection + BN),
    /// mask kernel + BN, cluster-logit BN, class head.</summary>
    internal const int PredictorLayerCount = 10;

    /// <summary>Kernel of the pixel-space head's depthwise convolution (5, deeplab2's PanopticDeepLabSingleHead).</summary>
    internal const int PixelHeadKernel = 5;

    /// <summary>Layers of one decoder stage.</summary>
    internal const int StageLayerCount = 19 + PredictorLayerCount;

    /// <summary>Layers after the last stage: class and mask embedding projections (with BN) and the final predictor.</summary>
    internal const int FinalLayerCount = 4 + PredictorLayerCount;

    /// <summary>The cluster-logit BatchNorm's initial scale (<c>_pixel_space_mask_batch_norm</c>, 0.1).</summary>
    internal const double MaskLogitNormInitialScale = 0.1;

    /// <summary>
    /// The decoder's parameters (BN: scale and shift per channel), mirroring <see cref="CreateLayers"/>: the initial
    /// centers, each stage on its pixel features of <paramref name="stageInputs"/> channels (k-means cross-attention with
    /// its predictor, self-attention, FFN), the class and mask embedding projections and the final predictor on
    /// <paramref name="finalPixelChannels"/> channels.
    /// </summary>
    internal static long ParameterCount(KMaXDecoderShape shape, int clusters, IReadOnlyList<int> stageInputs, int finalPixelChannels)
    {
        long q = shape.QueryDim, v = shape.ValueDim, qkv = 2L * shape.KeyDim + shape.ValueDim, f = shape.FeedForwardDim;
        long total = (long)clusters * q;
        foreach (int input in stageInputs)
        {
            total += input * q + 2 * q;                                  // pixel bottleneck projection
            total += q * q + 2 * q + q * v + 2 * v;                      // query and value projections
            total += PredictorParameterCount(shape, (int)q);
            total += 2 * v + v * q + 2 * q;                              // retrieved value BN, k-means output projection
            total += q * qkv + 2 * qkv + 2L * shape.Heads + 2 * v + v * q + 2 * q; // self-attention
            total += q * f + 2 * f + f * q + 2 * q;                      // FFN
        }

        return total + 2 * (q * q + 2 * q) + PredictorParameterCount(shape, finalPixelChannels);
    }

    private static long PredictorParameterCount(KMaXDecoderShape shape, int input)
    {
        long c = input, h = shape.PixelHeadDim, p = shape.PixelDim, q = shape.QueryDim, k = shape.Classes;
        return c * 25 + 2 * c + c * h + 2 * h + h * p + p + 2 * p + q * p + 2 * p + 2 + q * k + k;
    }

    /// <summary>All layers of the decoder: the initial centers, the stages and the final heads.</summary>
    internal static int LayerCount(int stages) => 1 + stages * StageLayerCount + FinalLayerCount;

    /// <summary>Creates the decoder's layers, in the order <see cref="Run"/> reads them.</summary>
    /// <param name="shape">The decoder widths.</param>
    /// <param name="stages">Number of decoder stages.</param>
    /// <param name="finalPixelChannels">Width of the finest pixel features the final predictor reads (kMaX-DeepLab's
    /// stride-4 pixel-decoder output, 256); <see cref="KMaXDecoderShape.PixelDim"/> when omitted.</param>
    internal static IEnumerable<ILayer<T>> CreateLayers<T>(KMaXDecoderShape shape, int stages, int? finalPixelChannels = null)
    {
        // The learnable initial cluster centers, read on the identity (an embedding table).
        yield return new DenseLayer<T>(shape.QueryDim, biasMode: BiasMode.Never);
        for (int s = 0; s < stages; s++)
        {
            yield return Linear<T>(shape.QueryDim); yield return Norm<T>();           // pixel bottleneck projection
            yield return Linear<T>(shape.QueryDim); yield return Norm<T>();           // query projection
            yield return Linear<T>(shape.ValueDim); yield return Norm<T>();           // value projection
            foreach (var layer in CreatePredictorLayers<T>(shape, shape.QueryDim)) yield return layer; // pixel head, mask kernel, class head
            yield return Norm<T>();                                                   // retrieved k-means value
            yield return Linear<T>(shape.QueryDim); yield return ZeroNorm<T>();       // k-means output projection
            yield return Linear<T>(2 * shape.KeyDim + shape.ValueDim); yield return Norm<T>(); // fused Q/K/V
            yield return Norm<T>();                                                   // similarity, per head
            yield return Norm<T>();                                                   // retrieved attention value
            yield return Linear<T>(shape.QueryDim); yield return ZeroNorm<T>();       // attention output projection
            yield return Linear<T>(shape.FeedForwardDim); yield return Norm<T>();     // FFN up
            yield return Linear<T>(shape.QueryDim); yield return ZeroNorm<T>();       // FFN down
        }

        yield return Linear<T>(shape.QueryDim); yield return Norm<T>();               // class embedding projection
        yield return Linear<T>(shape.QueryDim); yield return Norm<T>();               // mask embedding projection
        foreach (var layer in CreatePredictorLayers<T>(shape, finalPixelChannels ?? shape.PixelDim)) yield return layer;
    }

    /// <param name="shape">The decoder widths.</param>
    /// <param name="inputChannels">Width of the pixel features the predictor reads: a stage's bottleneck
    /// (<see cref="KMaXDecoderShape.QueryDim"/>) or the finest pixel-decoder features.</param>
    internal static IEnumerable<ILayer<T>> CreatePredictorLayers<T>(KMaXDecoderShape shape, int inputChannels)
    {
        yield return ConvolutionalLayer<T>.WithInputDepth(inputChannels, inputChannels, PixelHeadKernel, 1, PixelHeadKernel / 2,
            groups: inputChannels, biasMode: BiasMode.Never);                       // 5x5 depthwise convolution
        yield return Norm<T>();
        yield return ConvolutionalLayer<T>.WithInputDepth(inputChannels, shape.PixelHeadDim, 1, 1, 0,
            biasMode: BiasMode.Never);                                              // 1x1 convolution to the head width
        yield return Norm<T>();
        yield return new DenseLayer<T>(shape.PixelDim); yield return Norm<T>();      // pixel key projection (bias, as the reference)
        yield return Linear<T>(shape.PixelDim); yield return Norm<T>();              // mask kernel (query) projection
        var maskNorm = SyncBatchNorm<T>(1);
        maskNorm.GetGamma().Fill(MathHelper.GetNumericOperations<T>().FromDouble(MaskLogitNormInitialScale));
        yield return maskNorm;
        yield return new DenseLayer<T>(shape.Classes);                               // class head
    }

    private static DenseLayer<T> Linear<T>(int width) => new DenseLayer<T>(width, biasMode: BiasMode.Never);

    /// <summary>
    /// kMaX-DeepLab's normalization (the PyTorch port's <c>get_norm('syncbn')</c>: <c>SyncBatchNorm(eps=1e-3,
    /// momentum=0.01)</c>, deeplab2's Keras defaults), shared by the transformer and pixel decoders: epsilon 1e-3, and the
    /// running statistics keep 0.99 of their value per step.
    /// </summary>
    internal static BatchNormalizationLayer<T> SyncBatchNorm<T>(int? channels = null)
        => channels is int c ? new BatchNormalizationLayer<T>(c, SyncBatchNormEpsilon, SyncBatchNormMomentum)
            : new BatchNormalizationLayer<T>(SyncBatchNormEpsilon, SyncBatchNormMomentum);

    private const double SyncBatchNormEpsilon = 1e-3;
    private const double SyncBatchNormMomentum = 0.99;

    private static BatchNormalizationLayer<T> Norm<T>() => SyncBatchNorm<T>();

    private static BatchNormalizationLayer<T> ZeroNorm<T>()
    {
        var norm = SyncBatchNorm<T>();
        norm.ZeroInitGamma();
        return norm;
    }

    /// <summary>
    /// Runs the decoder.
    /// </summary>
    /// <param name="layers">The model's layers.</param>
    /// <param name="start">Index of the decoder's first layer (the initial centers).</param>
    /// <param name="shape">The decoder widths.</param>
    /// <param name="scales">Pixel features <c>[B, Dp, h * w]</c> with their sizes, in reading order (coarse to fine);
    /// stage <c>t</c> of <paramref name="stages"/> reads scale <c>floor(t * S / stages)</c>.</param>
    /// <param name="stages">Number of decoder stages (6 in the paper: two per scale).</param>
    /// <param name="finest">The finest pixel features <c>[B, Dp, h * w]</c> the final predictor reads.</param>
    /// <param name="finestHeight">Height of <paramref name="finest"/>.</param>
    /// <param name="finestWidth">Width of <paramref name="finest"/>.</param>
    /// <param name="numClusters">Number of cluster centers <c>N</c>.</param>
    /// <returns>Every stage's prediction, then the final prediction.</returns>
    internal static IReadOnlyList<KMaXPrediction<T>> Run<T>(
        IReadOnlyList<ILayer<T>> layers, int start, KMaXDecoderShape shape,
        IReadOnlyList<(Tensor<T> Features, int Height, int Width)> scales, int stages,
        Tensor<T> finest, int finestHeight, int finestWidth, int numClusters)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        if (scales is null) throw new ArgumentNullException(nameof(scales));
        if (finest is null) throw new ArgumentNullException(nameof(finest));
        if (scales.Count == 0) throw new ArgumentException("At least one pixel-feature scale is required.", nameof(scales));
        if (stages < 1) throw new ArgumentOutOfRangeException(nameof(stages), "At least one decoder stage is required.");
        if (start < 0 || start + LayerCount(stages) > layers.Count)
            throw new ArgumentException("The layer list does not hold the decoder's layers at the given start.", nameof(layers));

        var engine = AiDotNetEngine.Current;
        int b = finest.Shape[0];
        var identity = engine.TensorOneHot<T>(engine.TensorArange<int>(0, numClusters, 1), numClusters);
        var centers = engine.TensorBroadcastTo(
            engine.Reshape(layers[start].Forward(identity), new[] { 1, numClusters, shape.QueryDim }),
            new[] { b, numClusters, shape.QueryDim });

        var predictions = new List<KMaXPrediction<T>>(stages + 1);
        for (int t = 0; t < stages; t++)
        {
            var scale = scales[(int)((long)t * scales.Count / stages)];
            (centers, var prediction) = Stage(layers, start + 1 + t * StageLayerCount, shape, centers,
                scale.Features, scale.Height, scale.Width);
            predictions.Add(prediction);
        }

        int final = start + 1 + stages * StageLayerCount;
        var classEmbeddings = AiDotNet.Helpers.ActivationHelper.ExactGelu(ProjectNorm(layers[final], layers[final + 1], centers), engine);
        var maskEmbeddings = AiDotNet.Helpers.ActivationHelper.ExactGelu(ProjectNorm(layers[final + 2], layers[final + 3], centers), engine);
        predictions.Add(Predict(layers, final + 4, shape, classEmbeddings, maskEmbeddings,
            engine.TensorPermute(finest, new[] { 0, 2, 1 }), finestHeight, finestWidth));
        return predictions;
    }

    /// <summary>One kMaX transformer layer: k-means cross-attention, self-attention and FFN on the centers.</summary>
    internal static (Tensor<T> Centers, KMaXPrediction<T> Prediction) Stage<T>(
        IReadOnlyList<ILayer<T>> layers, int start, KMaXDecoderShape shape, Tensor<T> centers,
        Tensor<T> pixelFeatures, int height, int width)
    {
        var engine = AiDotNetEngine.Current;
        var pixels = AiDotNet.Helpers.ActivationHelper.ExactGelu(engine.TensorPermute(pixelFeatures, new[] { 0, 2, 1 }), engine);            // [B, hw, Dp]
        var pixelSpace = AiDotNet.Helpers.ActivationHelper.ExactGelu(ProjectNorm(layers[start], layers[start + 1], pixels), engine);          // [B, hw, Dq]
        var querySpace = AiDotNet.Helpers.ActivationHelper.ExactGelu(ProjectNorm(layers[start + 2], layers[start + 3], centers), engine);     // [B, N, Dq]
        var pixelValue = ProjectNorm(layers[start + 4], layers[start + 5], pixelSpace);                     // [B, hw, Dv]
        var prediction = Predict(layers, start + 6, shape, querySpace, querySpace, pixelSpace, height, width);

        // k-means cross-attention: cluster-wise argmax of the cluster logits, then the assigned values summed into
        // each cluster center.
        int p = start + 6 + PredictorLayerCount;
        var assignment = HardAssignment(prediction.MaskLogits);                                             // [B, N, hw]
        var update = Rows(layers[p], engine.TensorMatMul(assignment, pixelValue));                          // [B, N, Dv]
        update = ProjectNorm(layers[p + 1], layers[p + 2], update);
        centers = engine.TensorAdd(centers, update);

        // Self-attention among the cluster centers, on the query projection taken before the k-means update.
        var qkv = ProjectNorm(layers[p + 3], layers[p + 4], querySpace);                                    // [B, N, 2Dk + Dv]
        var query = engine.TensorNarrow(qkv, 2, 0, shape.KeyDim);
        var key = engine.TensorNarrow(qkv, 2, shape.KeyDim, shape.KeyDim);
        var value = engine.TensorNarrow(qkv, 2, 2 * shape.KeyDim, shape.ValueDim);
        var attended = SelfAttention(query, key, value, shape.Heads, layers[p + 5], layers[p + 6]);
        centers = AiDotNet.Helpers.ActivationHelper.ExactGelu(engine.TensorAdd(centers, ProjectNorm(layers[p + 7], layers[p + 8], attended)), engine);

        // FFN.
        var hidden = AiDotNet.Helpers.ActivationHelper.ExactGelu(ProjectNorm(layers[p + 9], layers[p + 10], centers), engine);
        centers = AiDotNet.Helpers.ActivationHelper.ExactGelu(engine.TensorAdd(centers, ProjectNorm(layers[p + 11], layers[p + 12], hidden)), engine);
        return (centers, prediction);
    }

    /// <summary>
    /// The one-hot cluster-wise argmax <c>[B, N, hw]</c> of <paramref name="maskLogits"/> (each pixel goes to the
    /// cluster with the largest logit), computed without a gradient as in the reference.
    /// </summary>
    internal static Tensor<T> HardAssignment<T>(Tensor<T> maskLogits)
    {
        var engine = AiDotNetEngine.Current;
        int b = maskLogits.Shape[0], n = maskLogits.Shape[1], hw = maskLogits.Shape[2];
        var detached = engine.StopGradient(maskLogits);
        // The winners are flattened before the one-hot and the batch axis restored after it, so the result is
        // [B, hw, N] whatever rank TensorOneHot gives a [B, hw] index tensor.
        var winners = engine.TensorArgMax(detached, 1).Reshape(new[] { b * hw });
        var oneHot = engine.Reshape(engine.TensorOneHot<T>(winners, n), new[] { b, hw, n });
        return engine.TensorPermute(oneHot, new[] { 0, 2, 1 });
    }

    /// <summary>
    /// kMaXPredictor: class logits from the class embeddings, cluster logits on the normalized pixel keys of the
    /// pixel-space head (5x5 depthwise conv, BN, GELU; 1x1 conv, BN, GELU; biased 1x1 key projection, BN; L2 norm).
    /// </summary>
    internal static KMaXPrediction<T> Predict<T>(
        IReadOnlyList<ILayer<T>> layers, int start, KMaXDecoderShape shape, Tensor<T> classEmbeddings,
        Tensor<T> maskEmbeddings, Tensor<T> pixels, int height, int width)
    {
        var engine = AiDotNetEngine.Current;
        int b = pixels.Shape[0], hw = pixels.Shape[1], c = pixels.Shape[2], n = maskEmbeddings.Shape[1];
        if (hw != height * width) throw new ArgumentException("The pixel features do not match the given size.", nameof(pixels));
        var spatial = engine.Reshape(engine.TensorPermute(pixels, new[] { 0, 2, 1 }), new[] { b, c, height, width });
        spatial = AiDotNet.Helpers.ActivationHelper.ExactGelu(layers[start + 1].Forward(layers[start].Forward(spatial)), engine);               // 5x5 depthwise
        spatial = AiDotNet.Helpers.ActivationHelper.ExactGelu(layers[start + 3].Forward(layers[start + 2].Forward(spatial)), engine);           // 1x1 to the head width
        var head = engine.TensorPermute(engine.Reshape(spatial, new[] { b, spatial.Shape[1], hw }), new[] { 0, 2, 1 }); // [B, hw, Dh]
        var key = MaskClassificationOps.NormalizeAxis(ProjectNorm(layers[start + 4], layers[start + 5], head), 2); // [B, hw, Dp]
        var keyT = engine.TensorPermute(key, new[] { 0, 2, 1 });                                                // [B, Dp, hw]
        var kernel = ProjectNorm(layers[start + 6], layers[start + 7], maskEmbeddings);                          // [B, N, Dp]
        var logits = engine.TensorMatMul(kernel, keyT);                                                          // [B, N, hw]
        logits = engine.Reshape(layers[start + 8].Forward(engine.Reshape(logits, new[] { b * n * hw, 1 })), new[] { b, n, hw });
        var classLogits = AddVoidBias(Rows(layers[start + 9], classEmbeddings), shape);
        return new KMaXPrediction<T>(classLogits, logits, keyT, height, width);
    }

    /// <summary>
    /// Adds <see cref="KMaXDecoderShape.VoidLogitBias"/> to the void (last) logit of <c>[B, N, C]</c> class logits, a
    /// constant (not a parameter) as in deeplab2's <c>add_bias_towards_void</c>.
    /// </summary>
    internal static Tensor<T> AddVoidBias<T>(Tensor<T> classLogits, KMaXDecoderShape shape)
    {
        var engine = AiDotNetEngine.Current;
        int c = classLogits.Shape[2];
        var bias = new double[c];
        bias[c - 1] = shape.VoidLogitBias;
        var row = engine.Reshape(new Tensor<double>(new[] { c }, new Vector<double>(bias)).Cast<T>(), new[] { 1, 1, c });
        return engine.TensorAdd(classLogits, engine.TensorBroadcastTo(row, classLogits.Shape.ToArray()));
    }

    /// <summary>
    /// kMaX's AttentionOperation: per-head similarity <c>q . k</c> through a per-head BatchNorm, softmax over the
    /// keys, retrieved values through BatchNorm and GELU.
    /// </summary>
    private static Tensor<T> SelfAttention<T>(Tensor<T> q, Tensor<T> k, Tensor<T> v, int heads, ILayer<T> similarityNorm, ILayer<T> valueNorm)
    {
        var engine = AiDotNetEngine.Current;
        int b = q.Shape[0], n = q.Shape[1], dk = q.Shape[2] / heads, dv = v.Shape[2] / heads;
        var qh = SplitHeads(q, heads, dk);
        var kh = SplitHeads(k, heads, dk);
        var vh = SplitHeads(v, heads, dv);
        var similarity = engine.Reshape(engine.TensorMatMul(qh, engine.TensorPermute(kh, new[] { 0, 2, 1 })), new[] { b, heads, n, n });
        var weights = engine.Reshape(engine.TensorSoftmax(similarityNorm.Forward(similarity), 3), new[] { b * heads, n, n });
        var retrieved = MergeHeads(engine.TensorMatMul(weights, vh), b, heads, n, dv);
        return AiDotNet.Helpers.ActivationHelper.ExactGelu(Rows(valueNorm, retrieved), engine);
    }

    /// <summary><c>[B, L, H * d]</c> to <c>[B * H, L, d]</c>.</summary>
    internal static Tensor<T> SplitHeads<T>(Tensor<T> x, int heads, int headDim)
    {
        var engine = AiDotNetEngine.Current;
        int b = x.Shape[0], l = x.Shape[1];
        return engine.Reshape(
            engine.TensorPermute(engine.Reshape(x, new[] { b, l, heads, headDim }), new[] { 0, 2, 1, 3 }),
            new[] { b * heads, l, headDim });
    }

    /// <summary><c>[B * H, L, d]</c> to <c>[B, L, H * d]</c>.</summary>
    internal static Tensor<T> MergeHeads<T>(Tensor<T> x, int batch, int heads, int length, int headDim)
    {
        var engine = AiDotNetEngine.Current;
        return engine.Reshape(
            engine.TensorPermute(engine.Reshape(x, new[] { batch, heads, length, headDim }), new[] { 0, 2, 1, 3 }),
            new[] { batch, length, heads * headDim });
    }

    /// <summary>Applies a per-row layer to <c>[B, L, C]</c> as <c>[B * L, C]</c> (a 1x1 convolution or 1-D BN).</summary>
    internal static Tensor<T> Rows<T>(ILayer<T> layer, Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        int b = x.Shape[0], l = x.Shape[1];
        var y = layer.Forward(engine.Reshape(x, new[] { b * l, x.Shape[2] }));
        return engine.Reshape(y, new[] { b, l, y.Shape[1] });
    }

    private static Tensor<T> ProjectNorm<T>(ILayer<T> projection, ILayer<T> norm, Tensor<T> x) => Rows(norm, Rows(projection, x));
}

/// <summary>One memory level of the Mask2Former decoder: features <c>[B, D, h * w]</c> and their grid.</summary>
internal readonly record struct Mask2FormerMemoryLevel<T>(Tensor<T> Memory, int Height, int Width);

/// <summary>
/// Mask2Former's transformer decoder (Cheng et al. 2022, Sec. 3.2; the reference is
/// <c>MultiScaleMaskedTransformerDecoder</c>), built from standard layers held in the model's layer list. It serves
/// Mask2Former, OneFormer and OMG-Seg (multi-scale memory, linear or model-side class head, see
/// <see cref="Mask2FormerDecoderSpec"/>) and ODISE (single-scale, text-space class head; Xu et al. 2023).
/// </summary>
/// <remarks>
/// <para>
/// Learnable query features and query positional embeddings (<c>N x D</c>) are refined by <c>L</c> layers, each
/// masked cross-attention, then self-attention, then an FFN, each followed by a residual connection and LayerNorm
/// (post-norm, dropout 0, as Mask2Former's defaults):
/// </para>
/// <list type="number">
/// <item><c>X = LN(X + W_o MHA(W_q (X + P_q), W_k (F + P_f), W_v F; M))</c>, where the attention mask <c>M</c> blocks
/// the pixels the previous prediction gives <c>sigmoid &lt; 0.5</c> (no pixel is blocked for a query whose mask is
/// empty).</item>
/// <item><c>X = LN(X + W_o MHA(W_q (X + P_q), W_k (X + P_q), W_v X))</c>.</item>
/// <item><c>X = LN(X + W_2 ReLU(W_1 X))</c>.</item>
/// </list>
/// <para>
/// The prediction heads (on <c>LN(X)</c>) run before the first layer and after every layer: the mask is
/// <c>MLP(LN(X)) . F</c> (a 3-layer MLP) and the class embedding a linear map to the text space, as in ODISE, whose
/// void logit compares the embedding with a learnable null embedding. <c>P_f</c> is the fixed 2-D sine positional
/// encoding of the pixels (normalized, temperature 10000).
/// </para>
/// </remarks>
internal static class Mask2FormerTransformerDecoder
{
    /// <summary>Layers before the decoder layers: query features, query positions, decoder norm, class embedding,
    /// the 3-layer mask MLP and the null embedding.</summary>
    internal const int HeadLayerCount = 8;

    /// <summary>Layers of one decoder layer: cross-attention Q/K/V/O + LN, self-attention Q/K/V/O + LN, FFN + LN.</summary>
    internal const int BlockLayerCount = 13;

    /// <summary>The blocked-pixel score added before the softmax.</summary>
    private const double BlockedScore = -1e9;

    /// <summary>All decoder layers for <paramref name="numLayers"/> decoder layers.</summary>
    internal static int LayerCount(int numLayers) => HeadLayerCount + numLayers * BlockLayerCount;

    /// <summary>The single-scale text-space layout ODISE uses.</summary>
    internal static Mask2FormerDecoderSpec TextSpaceSpec(int hiddenDim, int feedForwardDim, int embeddingDim, int numLayers,
        int heads = 1, int queries = 0)
        => new(hiddenDim, feedForwardDim, numLayers, heads, queries, embeddingDim, TextSpace: true, Levels: 1, LearnedQueryFeatures: true);

    /// <summary>Creates the decoder's layers, in the order <see cref="Run"/> reads them (ODISE's text-space layout).</summary>
    internal static IEnumerable<ILayer<T>> CreateLayers<T>(int hiddenDim, int feedForwardDim, int embeddingDim, int numLayers)
        => CreateLayers<T>(TextSpaceSpec(hiddenDim, feedForwardDim, embeddingDim, numLayers));

    /// <summary>Creates the decoder's layers for <paramref name="spec"/>, in the order <see cref="Run{T}(IReadOnlyList{ILayer{T}}, int, Mask2FormerDecoderSpec, IReadOnlyList{Mask2FormerMemoryLevel{T}}, Tensor{T}, int, int, Tensor{T})"/> reads them.</summary>
    internal static IEnumerable<ILayer<T>> CreateLayers<T>(Mask2FormerDecoderSpec spec)
    {
        int hiddenDim = spec.Hidden, feedForwardDim = spec.FeedForward;
        IActivationFunction<T> relu = new ReLUActivation<T>();
        if (spec.LearnedQueryFeatures)
            yield return new DenseLayer<T>(hiddenDim, biasMode: BiasMode.Never);      // query_feat (an embedding table)
        yield return new DenseLayer<T>(hiddenDim, biasMode: BiasMode.Never);          // query_embed
        yield return new LayerNormalizationLayer<T>(hiddenDim);                       // decoder_norm
        if (spec.HasClassLayer)
            yield return new DenseLayer<T>(spec.ClassOutputs);                        // class_embed (K + 1, or the text space)
        yield return new DenseLayer<T>(hiddenDim, relu);                              // mask_embed MLP
        yield return new DenseLayer<T>(hiddenDim, relu);
        yield return new DenseLayer<T>(hiddenDim);
        if (spec.TextSpace)
            yield return new DenseLayer<T>(spec.ClassOutputs, biasMode: BiasMode.Never); // null (void) embedding
        if (spec.Levels > 1)
            yield return new DenseLayer<T>(hiddenDim, biasMode: BiasMode.Never);      // level_embed
        for (int l = 0; l < spec.Layers; l++)
        {
            for (int p = 0; p < 4; p++) yield return new DenseLayer<T>(hiddenDim);     // cross-attention Q, K, V, O
            yield return new LayerNormalizationLayer<T>(hiddenDim);
            for (int p = 0; p < 4; p++) yield return new DenseLayer<T>(hiddenDim);     // self-attention Q, K, V, O
            yield return new LayerNormalizationLayer<T>(hiddenDim);
            yield return new DenseLayer<T>(feedForwardDim, relu);                      // FFN
            yield return new DenseLayer<T>(hiddenDim);
            yield return new LayerNormalizationLayer<T>(hiddenDim);
        }
    }

    /// <summary>
    /// Runs ODISE's single-scale decoder on the mask features <paramref name="pixel"/> <c>[B, D, h * w]</c>, which are
    /// both the cross-attention memory and what the masks are read from.
    /// </summary>
    /// <returns>The prediction of the initial queries, then one per decoder layer (the last is the output).</returns>
    internal static IReadOnlyList<Mask2FormerPrediction<T>> Run<T>(
        IReadOnlyList<ILayer<T>> layers, int start, int numQueries, int heads, int numLayers,
        Tensor<T> pixel, int height, int width)
    {
        if (pixel is null) throw new ArgumentNullException(nameof(pixel));
        var spec = TextSpaceSpec(pixel.Rank == 3 ? pixel.Shape[1] : 0, 0, 0, numLayers, heads, numQueries);
        return Run(layers, start, spec, new[] { new Mask2FormerMemoryLevel<T>(pixel, height, width) }, pixel, height, width, null);
    }

    /// <summary>
    /// Runs the decoder: masked cross-attention cycles through the memory <paramref name="levels"/> (level <c>i % L</c> at
    /// layer <c>i</c>, Mask2Former's round-robin over the 1/32, 1/16 and 1/8 maps), and every prediction reads its masks
    /// from <paramref name="maskFeatures"/> <c>[B, D, maskHeight * maskWidth]</c>.
    /// </summary>
    /// <param name="initialQueries">The initial query features <c>[B, N, D]</c> when the spec has no learned table.</param>
    /// <returns>The prediction of the initial queries, then one per decoder layer (the last is the output).</returns>
    internal static IReadOnlyList<Mask2FormerPrediction<T>> Run<T>(
        IReadOnlyList<ILayer<T>> layers, int start, Mask2FormerDecoderSpec spec, IReadOnlyList<Mask2FormerMemoryLevel<T>> levels,
        Tensor<T> maskFeatures, int maskHeight, int maskWidth, Tensor<T>? initialQueries)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        if (maskFeatures is null) throw new ArgumentNullException(nameof(maskFeatures));
        if (levels is null || levels.Count == 0) throw new ArgumentException("At least one memory level is required.", nameof(levels));
        if (spec.Layers < 1) throw new ArgumentOutOfRangeException(nameof(spec), "At least one decoder layer is required.");
        if (spec.Levels > 1 && levels.Count != spec.Levels)
            throw new ArgumentException($"The decoder was built for {spec.Levels} memory levels, got {levels.Count}.", nameof(levels));
        if (start < 0 || start + spec.LayerCount > layers.Count)
            throw new ArgumentException("The layer list does not hold the decoder's layers at the given start.", nameof(layers));
        var engine = AiDotNetEngine.Current;
        int b = maskFeatures.Shape[0], d = maskFeatures.Shape[1], numQueries = spec.Queries;
        if (maskFeatures.Shape[2] != maskHeight * maskWidth)
            throw new ArgumentException("The mask features do not match the given size.", nameof(maskFeatures));
        if (spec.Heads < 1 || d % spec.Heads != 0)
            throw new ArgumentException($"The number of heads ({spec.Heads}) must divide the hidden width ({d}).", nameof(spec));

        var identity = GetIdentity<T>(engine, numQueries);
        var queryShape = new[] { b, numQueries, d };
        Tensor<T> query;
        if (spec.LearnedQueryFeatures)
            query = engine.TensorBroadcastTo(engine.Reshape(layers[start + spec.QueryFeaturesIndex].Forward(identity), new[] { 1, numQueries, d }), queryShape);
        else
            query = initialQueries ?? throw new ArgumentNullException(nameof(initialQueries), "The decoder has no learned query features.");
        if (query.Rank != 3 || query.Shape[0] != b || query.Shape[1] != numQueries || query.Shape[2] != d)
            throw new ArgumentException($"The initial queries must be [{b}, {numQueries}, {d}].", nameof(initialQueries));
        var queryPosition = engine.TensorBroadcastTo(
            engine.Reshape(layers[start + spec.QueryEmbedIndex].Forward(identity), new[] { 1, numQueries, d }), queryShape);
        return RunWithQueries(layers, start, spec, levels, maskFeatures, maskHeight, maskWidth, query, queryPosition);
    }

    /// <summary>
    /// Runs the decoder from given queries and query positions <c>[B, M, D]</c> instead of its learned tables: the path
    /// OMG-LLaVA takes for the queries its LLM's <c>[SEG]</c> tokens project into the decoder's space. <c>M</c> need not
    /// be the decoder's query count.
    /// </summary>
    internal static IReadOnlyList<Mask2FormerPrediction<T>> RunWithQueries<T>(
        IReadOnlyList<ILayer<T>> layers, int start, Mask2FormerDecoderSpec spec, IReadOnlyList<Mask2FormerMemoryLevel<T>> levels,
        Tensor<T> maskFeatures, int maskHeight, int maskWidth, Tensor<T> query, Tensor<T> queryPosition)
    {
        if (query is null) throw new ArgumentNullException(nameof(query));
        if (queryPosition is null) throw new ArgumentNullException(nameof(queryPosition));
        var engine = AiDotNetEngine.Current;
        int b = maskFeatures.Shape[0], d = maskFeatures.Shape[1];
        if (query.Rank != 3 || query.Shape[0] != b || query.Shape[2] != d || !query.Shape.ToArray().SequenceEqual(queryPosition.Shape.ToArray()))
            throw new ArgumentException($"The queries and their positions must both be [{b}, M, {d}].", nameof(query));
        Tensor<T>? levelEmbedding = spec.Levels > 1
            ? layers[start + spec.LevelIndex].Forward(GetIdentity<T>(engine, spec.Levels))
            : null;                                                                                        // [L, D]
        var memories = new Tensor<T>[levels.Count];
        var memoryKeys = new Tensor<T>[levels.Count];
        for (int i = 0; i < levels.Count; i++)
        {
            var level = levels[i];
            int hw = level.Height * level.Width;
            if (level.Memory.Shape[0] != b || level.Memory.Shape[1] != d || level.Memory.Shape[2] != hw)
                throw new ArgumentException($"Memory level {i} must be [{b}, {d}, {hw}].", nameof(levels));
            var memory = engine.TensorPermute(level.Memory, new[] { 0, 2, 1 });                         // [B, HW, D]
            if (levelEmbedding is not null)
                memory = engine.TensorAdd(memory, engine.TensorBroadcastTo(engine.Reshape(
                    engine.TensorSlice(levelEmbedding, new[] { i, 0 }, new[] { 1, d }), new[] { 1, 1, d }), new[] { b, hw, d }));
            memories[i] = memory;
            memoryKeys[i] = engine.TensorAdd(memory, engine.TensorBroadcastTo(
                engine.Reshape(SinePositionEmbedding<T>(d, level.Height, level.Width), new[] { 1, hw, d }), new[] { b, hw, d }));
        }

        var predictions = new List<Mask2FormerPrediction<T>>(spec.Layers + 1);
        var prediction = Heads(layers, start, spec, query, maskFeatures, maskHeight, maskWidth);
        predictions.Add(prediction);
        for (int l = 0; l < spec.Layers; l++)
        {
            int s = start + spec.HeadLayerCount + l * BlockLayerCount;
            int levelIndex = l % levels.Count;
            var blocked = AttentionMask(ResizeMasks(prediction.MaskLogits, maskHeight, maskWidth,
                levels[levelIndex].Height, levels[levelIndex].Width));

            var positioned = engine.TensorAdd(query, queryPosition);
            var cross = Attend(Rows(layers[s], positioned), Rows(layers[s + 1], memoryKeys[levelIndex]),
                Rows(layers[s + 2], memories[levelIndex]), spec.Heads, blocked);
            query = Rows(layers[s + 4], engine.TensorAdd(query, Rows(layers[s + 3], cross)));

            positioned = engine.TensorAdd(query, queryPosition);
            var self = Attend(Rows(layers[s + 5], positioned), Rows(layers[s + 6], positioned), Rows(layers[s + 7], query), spec.Heads, null);
            query = Rows(layers[s + 9], engine.TensorAdd(query, Rows(layers[s + 8], self)));

            var ffn = Rows(layers[s + 11], Rows(layers[s + 10], query));
            query = Rows(layers[s + 12], engine.TensorAdd(query, ffn));

            prediction = Heads(layers, start, spec, query, maskFeatures, maskHeight, maskWidth);
            predictions.Add(prediction);
        }

        return predictions;
    }

    /// <summary>
    /// Mask logits <c>[B, N, h * w]</c> resized to <c>[B, N, h' * w']</c> (bilinear, <c>align_corners=False</c>), as
    /// Mask2Former resizes each prediction to the next layer's attention-mask size.
    /// </summary>
    internal static Tensor<T> ResizeMasks<T>(Tensor<T> maskLogits, int height, int width, int targetHeight, int targetWidth)
    {
        if (height == targetHeight && width == targetWidth) return maskLogits;
        var engine = AiDotNetEngine.Current;
        int b = maskLogits.Shape[0], n = maskLogits.Shape[1];
        var resized = AiDotNet.ComputerVision.Segmentation.SpatialResampling.Resize(
            engine, engine.Reshape(maskLogits, new[] { b, n, height, width }), targetHeight, targetWidth);
        return engine.Reshape(resized, new[] { b, n, targetHeight * targetWidth });
    }

    /// <summary>Mask2Former's prediction heads on <c>LN(X)</c>: the linear class head, or ODISE's text-space class embedding.</summary>
    private static Mask2FormerPrediction<T> Heads<T>(
        IReadOnlyList<ILayer<T>> layers, int start, Mask2FormerDecoderSpec spec, Tensor<T> query, Tensor<T> pixel, int height, int width)
    {
        var engine = AiDotNetEngine.Current;
        var normalized = Rows(layers[start + spec.NormIndex], query);
        int m = start + spec.MaskIndex;
        var maskEmbeddings = Rows(layers[m + 2], Rows(layers[m + 1], Rows(layers[m], normalized)));
        var maskLogits = engine.TensorMatMul(maskEmbeddings, pixel);                                    // [B, N, HW]
        if (!spec.HasClassLayer) return Mask2FormerPrediction<T>.WithoutClassHead(maskLogits, normalized, height, width);
        var classOutputs = Rows(layers[start + spec.ClassIndex], normalized);                           // [B, N, K + 1 | E]
        if (!spec.TextSpace) return new Mask2FormerPrediction<T>(maskLogits, classOutputs, height, width);
        var nullEmbedding = layers[start + spec.NullIndex].Forward(GetIdentity<T>(engine, 1)); // [1, E]
        var voidSimilarity = engine.TensorMatMul(
            MaskClassificationOps.NormalizeAxis(classOutputs, 2),
            engine.TensorTranspose(MaskClassificationOps.NormalizeAxis(nullEmbedding, 1)));              // [B, N, 1]
        return new Mask2FormerPrediction<T>(maskLogits, classOutputs, voidSimilarity, height, width);
    }

    /// <summary>
    /// Mask2Former's attention mask <c>[B, N, HW]</c>: 1 where a query may not attend (its previous mask has
    /// <c>sigmoid(logit) &lt; 0.5</c>), and all 0 for a query whose previous mask is empty.
    /// </summary>
    internal static Tensor<T> AttentionMask<T>(Tensor<T> maskLogits)
    {
        var engine = AiDotNetEngine.Current;
        if (engine.GetType() == typeof(AiDotNet.Tensors.Engines.CpuEngine)
            && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            && maskLogits.Rank == 3
            && maskLogits is not SparseTensor<T> && maskLogits.IsContiguous && !maskLogits.HasPendingGpuData
            && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
        {
            int b = maskLogits.Shape[0], n = maskLogits.Shape[1], hw = maskLogits.Shape[2];
            var result = new Tensor<T>(new[] { b, n, hw });
            if (b == 0 || n == 0 || hw == 0) return result;

            int rows = b * n;
            if (typeof(T) == typeof(float))
            {
                ref float src = ref System.Runtime.CompilerServices.Unsafe.As<T, float>(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(maskLogits.AsSpan()));
                ref float dst = ref System.Runtime.CompilerServices.Unsafe.As<T, float>(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int off = r * hw;
                    bool anyFg = false;
                    for (int p = 0; p < hw; p++)
                    {
                        if (System.Runtime.CompilerServices.Unsafe.Add(ref src, off + p) >= 0f)
                        {
                            anyFg = true;
                            break;
                        }
                    }
                    if (!anyFg) continue;
                    for (int p = 0; p < hw; p++)
                    {
                        System.Runtime.CompilerServices.Unsafe.Add(ref dst, off + p) =
                            System.Runtime.CompilerServices.Unsafe.Add(ref src, off + p) >= 0f ? 0f : 1f;
                    }
                }
                return result;
            }
            else
            {
                ref double src = ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(maskLogits.AsSpan()));
                ref double dst = ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int off = r * hw;
                    bool anyFg = false;
                    for (int p = 0; p < hw; p++)
                    {
                        if (System.Runtime.CompilerServices.Unsafe.Add(ref src, off + p) >= 0.0)
                        {
                            anyFg = true;
                            break;
                        }
                    }
                    if (!anyFg) continue;
                    for (int p = 0; p < hw; p++)
                    {
                        System.Runtime.CompilerServices.Unsafe.Add(ref dst, off + p) =
                            System.Runtime.CompilerServices.Unsafe.Add(ref src, off + p) >= 0.0 ? 0.0 : 1.0;
                    }
                }
                return result;
            }
        }

        var ops = MathHelper.GetNumericOperations<T>();
        var detached = engine.StopGradient(maskLogits);
        var foreground = engine.TensorGreaterEqual(detached, Tensor<T>.CreateDefault(detached.Shape.ToArray(), ops.Zero));
        var anyForeground = engine.ReduceMax(foreground, new[] { 2 }, true);
        return engine.TensorMultiply(
            engine.ScalarMinusTensor(ops.One, foreground),
            engine.TensorBroadcastTo(anyForeground, foreground.Shape.ToArray()));
    }

    /// <summary>
    /// Multi-head scaled dot-product attention of <c>[B, N, D]</c> queries over <c>[B, M, D]</c> keys and values;
    /// <paramref name="blocked"/> <c>[B, N, M]</c> (1 = blocked) applies to every head.
    /// </summary>
    internal static Tensor<T> Attend<T>(Tensor<T> q, Tensor<T> k, Tensor<T> v, int heads, Tensor<T>? blocked)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int b = q.Shape[0], n = q.Shape[1], m = k.Shape[1], headDim = q.Shape[2] / heads;
        var qh = KMaXTransformerDecoder.SplitHeads(q, heads, headDim);
        var kh = KMaXTransformerDecoder.SplitHeads(k, heads, headDim);
        var vh = KMaXTransformerDecoder.SplitHeads(v, heads, headDim);
        var scores = engine.TensorMultiplyScalar(
            engine.TensorMatMul(qh, engine.TensorPermute(kh, new[] { 0, 2, 1 })), ops.FromDouble(1.0 / Math.Sqrt(headDim)));
        if (blocked is not null)
        {
            var perHead = engine.Reshape(
                engine.TensorBroadcastTo(engine.Reshape(blocked, new[] { b, 1, n, m }), new[] { b, heads, n, m }),
                new[] { b * heads, n, m });
            var blockedFill = StaticTensorCache<T>.GetBlockedFill(b * heads, n, m, ops.FromDouble(BlockedScore));
            scores = engine.TensorWhere(perHead, blockedFill, scores);
        }

        var weights = engine.TensorSoftmax(scores, 2);
        return KMaXTransformerDecoder.MergeHeads(engine.TensorMatMul(weights, vh), b, heads, n, headDim);
    }

    /// <summary>
    /// Mask2Former's 2-D sine positional encoding <c>[h * w, d]</c> (<c>mask2former/modeling/transformer_decoder/
    /// position_encoding.py</c>, <c>PositionEmbeddingSine</c>, normalize=True, scale 2 pi, temperature 10000): the first
    /// <c>d / 2</c> channels encode the row, the rest the column, alternating sin and cos. The positions are DETR's
    /// <c>y_embed / (y_embed[-1] + eps)</c> over the 1-based cumulative sums, i.e. <c>(y + 1) / (H + eps)</c>, as in the
    /// official Mask2Former, OneFormer and Mask DINO code (no half-pixel shift). An odd <paramref name="d"/> keeps the
    /// first <paramref name="d"/> of <c>2 ceil(d / 2)</c> channels.
    /// </summary>
    private static class StaticTensorCache<T>
    {
        internal static readonly System.Collections.Concurrent.ConcurrentDictionary<(int D, int H, int W), Tensor<T>> SinePos = new();
        internal static readonly System.Collections.Concurrent.ConcurrentDictionary<int, Tensor<T>> Identity = new();
        internal static readonly System.Collections.Concurrent.ConcurrentDictionary<(int, int, int), Tensor<T>> BlockedFill = new();

        internal static Tensor<T> GetBlockedFill(int bh, int n, int m, T value)
        {
            if (BlockedFill.Count > 32) BlockedFill.Clear();
            return BlockedFill.GetOrAdd((bh, n, m), key => Tensor<T>.CreateDefault(new[] { key.Item1, key.Item2, key.Item3 }, value));
        }
    }

    internal static Tensor<T> GetIdentity<T>(IEngine engine, int n)
    {
        var cache = StaticTensorCache<T>.Identity;
        if (cache.TryGetValue(n, out var cached)) return cached;
        var ops = MathHelper.GetNumericOperations<T>();
        var data = new T[n * n];
        for (int i = 0; i < n; i++) data[i * n + i] = ops.One;
        var tensor = new Tensor<T>(new[] { n, n }, new Vector<T>(data));
        if (cache.Count > 32) cache.Clear();
        cache[n] = tensor;
        return tensor;
    }

    internal static Tensor<T> SinePositionEmbedding<T>(int d, int height, int width)
    {
        var cache = StaticTensorCache<T>.SinePos;
        var key = (d, height, width);
        if (cache.TryGetValue(key, out var cached)) return cached;

        int features = (d + 1) / 2;
        const double eps = 1e-6, scale = 2 * Math.PI, temperature = 10000.0;
        var invDimT = new double[features];
        for (int c = 0; c < features; c++)
            invDimT[c] = 1.0 / Math.Pow(temperature, 2.0 * (c / 2) / features);

        var table = new double[height * width * d];
        for (int y = 0; y < height; y++)
        {
            double yEmbed = (y + 1) / (height + eps) * scale;
            for (int x = 0; x < width; x++)
            {
                double xEmbed = (x + 1) / (width + eps) * scale;
                int row = (y * width + x) * d;
                for (int c = 0; c < features; c++)
                {
                    double phase = yEmbed * invDimT[c];
                    table[row + c] = (c & 1) == 0 ? Math.Sin(phase) : Math.Cos(phase);
                }
                for (int c = features; c < d; c++)
                {
                    int axisChannel = c - features;
                    double phase = xEmbed * invDimT[axisChannel];
                    table[row + c] = (axisChannel & 1) == 0 ? Math.Sin(phase) : Math.Cos(phase);
                }
            }
        }

        var result = new Tensor<double>(new[] { height * width, d }, new Vector<double>(table)).Cast<T>();
        if (cache.Count > 64) cache.Clear();
        cache[key] = result;
        return result;
    }

    private static Tensor<T> Rows<T>(ILayer<T> layer, Tensor<T> x) => KMaXTransformerDecoder.Rows(layer, x);
}
