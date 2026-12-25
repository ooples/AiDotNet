using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ComputerVision.Segmentation.Diffusion;

/// <summary>
/// ODISE's network after its feature extractor: Mask2Former's pixel and transformer decoders, <c>PooledMaskEmbed</c> and the
/// text category head. The features come from the diffusion model (<see cref="ODISENetwork{T}"/>) or from another
/// backbone at strides 4, 8, 16 and 32.
/// </summary>
internal sealed class ODISEHeads<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly ODISEConfiguration _configuration;

    public ODISEHeads(IEngine engine, List<LayerBase<T>> layers, ODISEConfiguration configuration, IMultiScaleBackbone<T> backbone,
        Tensor<T> classEmbeddings, Random? trainingRandom)
    {
        _constructionEngine = engine;
        _configuration = configuration;
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }

        IActivationFunction<T> identity = new IdentityActivation<T>(), relu = new ReLUActivation<T>();
        Mask2Former = new Mask2FormerNetwork<T>(engine, layers, configuration.Decoder, backbone, trainingRandom);
        int d = configuration.Decoder.Dim;
        PoolNorm = Own(new LayerNormalizationLayer<T>(d));
        PoolProjection = Own(new DenseLayer<T>(d, identity));
        EmbedNorm = Own(new LayerNormalizationLayer<T>(d));
        Embed1 = Own(new DenseLayer<T>(d, relu));
        Embed2 = Own(new DenseLayer<T>(d, relu));
        Embed3 = Own(new DenseLayer<T>(d, identity));
        LogitScale = Own(new BiasFreeLinearLayer<T>(1, 1));
        TextProjection = Own(new DenseLayer<T>(d, identity));
        NullEmbedding = Own(new BiasFreeLinearLayer<T>(1, configuration.TextDim));
        ClassEmbeddings = classEmbeddings;
    }

    public Mask2FormerNetwork<T> Mask2Former { get; }
    public LayerNormalizationLayer<T> PoolNorm { get; }
    public DenseLayer<T> PoolProjection { get; }
    public LayerNormalizationLayer<T> EmbedNorm { get; }
    public DenseLayer<T> Embed1 { get; }
    public DenseLayer<T> Embed2 { get; }
    public DenseLayer<T> Embed3 { get; }
    public BiasFreeLinearLayer<T> LogitScale { get; }
    public DenseLayer<T> TextProjection { get; }
    public BiasFreeLinearLayer<T> NullEmbedding { get; }

    /// <summary>
    /// The class embeddings <c>[K, TextDim]</c>: CLIP's text embeddings of the class names when a text encoder is given,
    /// otherwise a fixed set.
    /// </summary>
    public Tensor<T> ClassEmbeddings { get; set; }

    /// <summary>Sets the logit scale to <c>log(1 / temperature)</c>.</summary>
    public void Initialize()
        => LogitScale.SetParameters(new Vector<T>(new[] { NumOps.FromDouble(Math.Log(1.0 / _configuration.Temperature)) }));

    /// <summary>
    /// The predictions (initial queries, then one per decoder layer) with ODISE's class logits
    /// <c>[B, N, K + 1]</c>: <c>logit_scale</c> times the cosine similarity of the pooled mask embedding to the projected
    /// class embeddings, then to the null embedding.
    /// </summary>
    /// <param name="images">Images in [0, 1] <c>[B, 3, H, W]</c>.</param>
    /// <param name="classEmbeddings">Text embeddings <c>[K, TextDim]</c> of the categories to classify against (ODISE's
    /// open-vocabulary inference), or null for <see cref="ClassEmbeddings"/>.</param>
    public IReadOnlyList<Mask2FormerPrediction<T>> Forward(Tensor<T> images, Tensor<T>? classEmbeddings = null)
    {
        var categories = classEmbeddings ?? ClassEmbeddings;
        if (categories.Rank != 2 || categories.Shape[1] != _configuration.TextDim)
            throw new ArgumentException($"The class embeddings must be [K, {_configuration.TextDim}].", nameof(classEmbeddings));
        var (maskFeatures, levels) = Mask2Former.Encode(images);
        int b = maskFeatures.Shape[0], d = maskFeatures.Shape[1], hw = maskFeatures.Shape[2] * maskFeatures.Shape[3];
        var pixels = _engine.TensorPermute(_engine.Reshape(maskFeatures, new[] { b, d, hw }), new[] { 0, 2, 1 }); // [B, HW, D]
        var text = TextProjection.Forward(_engine.TensorConcatenate(new[] { categories, Values(NullEmbedding) }, 0));
        var normalizedText = _engine.TensorTranspose(MaskClassificationOps.NormalizeAxis(text, 1));            // [D, K + 1]
        var scale = _engine.TensorExp(Values(LogitScale));
        return Mask2Former.Decode(maskFeatures, levels).Select(prediction => Classify(prediction, pixels, normalizedText, scale)).ToList();
    }

    private Mask2FormerPrediction<T> Classify(Mask2FormerPrediction<T> prediction, Tensor<T> pixels, Tensor<T> text, Tensor<T> scale)
    {
        // MaskPooling (hard, threshold 0.5 on the detached sigmoid) of the mask features.
        var detached = _engine.StopGradient(prediction.MaskLogits);
        var binary = _engine.TensorGreaterThan(detached, Tensor<T>.CreateDefault(detached.Shape.ToArray(), NumOps.Zero));
        var area = _engine.TensorAddScalar(_engine.ReduceSum(binary, new[] { 2 }, true), MaskClassificationOps.PositiveTolerance<T>(1e-8));
        var pooled = _engine.TensorMatMul(_engine.TensorDivide(binary, _engine.TensorBroadcastTo(area, binary.Shape.ToArray())), pixels);
        var x = _engine.TensorAdd(Rows(PoolProjection, Rows(PoolNorm, pooled)), prediction.Queries);
        var embedding = Rows(Embed3, Rows(Embed2, Rows(Embed1, Rows(EmbedNorm, x))));
        var similarity = _engine.TensorMatMul(MaskClassificationOps.NormalizeAxis(embedding, 2), text);      // [B, N, K + 1]
        // logit_scale.exp() clamped at 100.
        var clamped = _engine.TensorMin(scale, Tensor<T>.CreateDefault(scale.Shape.ToArray(), NumOps.FromDouble(100)));
        var logits = _engine.TensorMultiply(similarity, _engine.TensorBroadcastTo(_engine.Reshape(clamped, new[] { 1, 1, 1 }), similarity.Shape.ToArray()));
        return prediction.WithClassLogits(logits);
    }

    private Tensor<T> Rows(ILayer<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    private static Tensor<T> Values(BiasFreeLinearLayer<T> holder)
        => holder.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One })));
}
