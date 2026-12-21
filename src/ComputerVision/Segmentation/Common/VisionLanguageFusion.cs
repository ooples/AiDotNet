using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// GLIP's and UNINEXT's bi-directional cross-attention early-fusion block (<c>BiAttentionBlockForCheckpoint</c> over
/// <c>BiMultiHeadAttention</c>, MasterBin-IIAU/UNINEXT <c>uninext/models/deformable_detr/fuse_helper.py</c>): both
/// modalities are layer-normalized, one attention map between the visual tokens' queries and the prompt tokens' keys is
/// softmaxed over the prompts for the visual update and over the visual tokens for the prompt update, and each update
/// joins its (normalized) input through a learned per-channel layer scale.
/// </summary>
/// <remarks>
/// <c>v' = LN(v) + gamma_v * out_v(softmax_L(A) W_lv LN(l))</c> and <c>l' = LN(l) + gamma_l * out_l(softmax_S(A^T) W_vv LN(v))</c>
/// with <c>A = (W_v LN(v) / sqrt(d_h)) (W_l LN(l))^T</c> per head, clamped to +-50000 as the reference. Prompt padding is
/// not needed: every prompt token is valid. In training both attention maps take the reference's dropout (0.1).
/// </remarks>
internal sealed class BiAttentionFusionBlock<T>
{
    private readonly IEngine _engine;
    private readonly int _embed;
    private readonly int _heads;

    public BiAttentionFusionBlock(IEngine engine, List<LayerBase<T>> layers, int visualDim, int textDim, int embedDim, int heads)
    {
        if (embedDim % heads != 0) throw new ArgumentException("The fusion heads must divide the fusion width.", nameof(heads));
        _engine = engine;
        _embed = embedDim;
        _heads = heads;
        VisualDim = visualDim;
        TextDim = textDim;
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }

        VisualNorm = Own(new LayerNormalizationLayer<T>(visualDim, 1e-5));
        TextNorm = Own(new LayerNormalizationLayer<T>(textDim, 1e-5));
        VisualQuery = Own(new DenseLayer<T>(embedDim));
        TextKey = Own(new DenseLayer<T>(embedDim));
        VisualValue = Own(new DenseLayer<T>(embedDim));
        TextValue = Own(new DenseLayer<T>(embedDim));
        VisualOutput = Own(new DenseLayer<T>(visualDim));
        TextOutput = Own(new DenseLayer<T>(textDim));
        VisualScale = Own(new DenseLayer<T>(visualDim, biasMode: Enums.BiasMode.Never));
        TextScale = Own(new DenseLayer<T>(textDim, biasMode: Enums.BiasMode.Never));
    }

    internal int VisualDim { get; }
    internal int TextDim { get; }

    /// <summary><c>layer_norm_v</c>, <c>layer_norm_l</c>.</summary>
    internal LayerNormalizationLayer<T> VisualNorm { get; }
    internal LayerNormalizationLayer<T> TextNorm { get; }

    /// <summary><c>v_proj</c>, <c>l_proj</c>, <c>values_v_proj</c>, <c>values_l_proj</c>, <c>out_v_proj</c>, <c>out_l_proj</c>.</summary>
    internal DenseLayer<T> VisualQuery { get; }
    internal DenseLayer<T> TextKey { get; }
    internal DenseLayer<T> VisualValue { get; }
    internal DenseLayer<T> TextValue { get; }
    internal DenseLayer<T> VisualOutput { get; }
    internal DenseLayer<T> TextOutput { get; }

    /// <summary><c>gamma_v</c>, <c>gamma_l</c>: per-channel layer scales, read as a bias-free dense layer of a constant 1.</summary>
    internal DenseLayer<T> VisualScale { get; }
    internal DenseLayer<T> TextScale { get; }

    /// <summary>The block's parameter count.</summary>
    internal static long ParameterCount(int visualDim, int textDim, int embedDim)
    {
        long v = visualDim, l = textDim, e = embedDim;
        return 2 * v + 2 * l + 2 * (v * e + e) + 2 * (l * e + e) + (e * v + v) + (e * l + l) + v + l;
    }

    /// <summary>
    /// The reference initialization (<c>BiMultiHeadAttention._reset_parameters</c>: Xavier-uniform projections with zero
    /// biases; LayerNorms at 1 and 0; both layer scales at <paramref name="layerScale"/>, <c>1 / ENC_LAYERS</c> in UNINEXT).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("One-time fusion initialization from host random draws.")]
    internal void Initialize(Random random, double layerScale)
    {
        void Xavier(DenseLayer<T> layer, int inputs, int outputs)
        {
            double bound = Math.Sqrt(6.0 / (inputs + outputs));
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(_engine, layer, inputs, outputs,
                () => (random.NextDouble() * 2 - 1) * bound, () => 0.0);
        }

        Xavier(VisualQuery, VisualDim, _embed);
        Xavier(TextKey, TextDim, _embed);
        Xavier(VisualValue, VisualDim, _embed);
        Xavier(TextValue, TextDim, _embed);
        Xavier(VisualOutput, _embed, VisualDim);
        Xavier(TextOutput, _embed, TextDim);
        foreach (var (scale, width) in new[] { (VisualScale, VisualDim), (TextScale, TextDim) })
        {
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                scale.Forward(new Tensor<T>(new[] { 1, 1 }));
            var weights = scale.GetWeights();
            weights.AsWritableSpan().Fill(MathHelper.GetNumericOperations<T>().FromDouble(layerScale));
            weights.IncrementVersion();
            _engine.InvalidatePersistentTensor(weights);
        }
    }

    /// <summary>Fuses visual tokens <c>[B, S, Dv]</c> with prompt tokens <c>[B, L, Dl]</c>; returns both updated. With
    /// <paramref name="dropout"/> (training) both attention-probability maps are dropped at <paramref name="rate"/>
    /// (<c>F.dropout(attn_weights_v / _l, p=0.1)</c>), the masks drawn from it.</summary>
    public (Tensor<T> Visual, Tensor<T> Text) Forward(Tensor<T> visual, Tensor<T> text, Random? dropout = null, double rate = 0)
    {
        var engine = _engine;
        var ops = MathHelper.GetNumericOperations<T>();
        int b = visual.Shape[0], s = visual.Shape[1], l = text.Shape[1], hd = _embed / _heads;
        var v = KMaXTransformerDecoder.Rows(VisualNorm, visual);
        var t = KMaXTransformerDecoder.Rows(TextNorm, text);
        Tensor<T> Split(Tensor<T> x, int n)
            => engine.Reshape(engine.TensorPermute(engine.Reshape(x, new[] { b, n, _heads, hd }), new[] { 0, 2, 1, 3 }), new[] { b * _heads, n, hd });
        Tensor<T> Merge(Tensor<T> x, int n)
            => engine.Reshape(engine.TensorPermute(engine.Reshape(x, new[] { b, _heads, n, hd }), new[] { 0, 2, 1, 3 }), new[] { b, n, _embed });

        var query = Split(engine.TensorMultiplyScalar(KMaXTransformerDecoder.Rows(VisualQuery, v), ops.FromDouble(1.0 / Math.Sqrt(hd))), s);
        var key = Split(KMaXTransformerDecoder.Rows(TextKey, t), l);
        var visualValues = Split(KMaXTransformerDecoder.Rows(VisualValue, v), s);
        var textValues = Split(KMaXTransformerDecoder.Rows(TextValue, t), l);
        var limit = ops.FromDouble(50000);
        var scores = engine.TensorClamp(engine.BatchMatMul(query, engine.TensorPermute(key, new[] { 0, 2, 1 })),
            ops.FromDouble(-50000), limit);                                                                 // [B*h, S, L]
        Tensor<T> Drop(Tensor<T> probabilities)
        {
            if (dropout is null || rate <= 0) return probabilities;
            var mask = AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(probabilities.Shape.ToArray(), dropout, rate);
            return engine.TensorMultiply(probabilities, mask);
        }

        var toVisual = engine.BatchMatMul(Drop(engine.Softmax(scores, axis: 2)), textValues);                // [B*h, S, hd]
        var toText = engine.BatchMatMul(Drop(engine.Softmax(engine.TensorPermute(scores, new[] { 0, 2, 1 }), axis: 2)), visualValues); // [B*h, L, hd]
        var deltaVisual = KMaXTransformerDecoder.Rows(VisualOutput, Merge(toVisual, s));
        var deltaText = KMaXTransformerDecoder.Rows(TextOutput, Merge(toText, l));
        var one = new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { ops.One }));
        Tensor<T> Scale(DenseLayer<T> layer, Tensor<T> delta)
            => engine.TensorMultiply(delta, engine.TensorBroadcastTo(engine.Reshape(layer.Forward(one), new[] { 1, 1, delta.Shape[2] }), delta.Shape.ToArray()));
        return (engine.TensorAdd(v, Scale(VisualScale, deltaVisual)), engine.TensorAdd(t, Scale(TextScale, deltaText)));
    }
}

/// <summary>
/// UNINEXT's retrieval head (<c>VL_Align</c>, MasterBin-IIAU/UNINEXT <c>uninext/models/deformable_detr/deformable_detr.py</c>,
/// GLIP's dot-product token head): each query's score for each prompt is the dot product of the query with the projected
/// L2-normalized prompt embedding, divided by <c>exp(log_scale)</c>, plus a prompt bias <c>e . bias_lang + bias0</c>.
/// </summary>
internal sealed class PromptRetrievalHead<T>
{
    private readonly IEngine _engine;

    public PromptRetrievalHead(IEngine engine, List<ILayer<T>> layers, int dim, int textDim)
    {
        _engine = engine;
        Dim = dim;
        TextDim = textDim;
        TextProjection = new DenseLayer<T>(dim);
        PromptBias = new DenseLayer<T>(1);
        LogScale = new DenseLayer<T>(1, biasMode: Enums.BiasMode.Never);
        layers.Add(TextProjection);
        layers.Add(PromptBias);
        layers.Add(LogScale);
    }

    internal int Dim { get; }
    internal int TextDim { get; }

    /// <summary><c>dot_product_projection_text</c> (<c>Dl -> D</c>).</summary>
    internal DenseLayer<T> TextProjection { get; }

    /// <summary><c>bias_lang</c> (weights) and <c>bias0</c> (bias) as one <c>Dl -> 1</c> dense layer.</summary>
    internal DenseLayer<T> PromptBias { get; }

    /// <summary><c>log_scale</c>, read as a bias-free dense layer of a constant 1.</summary>
    internal DenseLayer<T> LogScale { get; }

    internal static long ParameterCount(int dim, int textDim) => (long)textDim * dim + dim + textDim + 1 + 1;

    /// <summary>
    /// The reference initialization: the projection at torch's <c>nn.Linear</c> default, <c>bias_lang</c> zero,
    /// <c>bias0 = -log((1 - 0.01) / 0.01)</c> (DYHEAD.PRIOR_PROB) and <c>log_scale</c> 0 (DYHEAD.LOG_SCALE).
    /// </summary>
    internal void Initialize(Random random)
    {
        double bound = 1.0 / Math.Sqrt(TextDim);
        double Draw() => (random.NextDouble() * 2 - 1) * bound;
        AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(_engine, TextProjection, TextDim, Dim, Draw, Draw);
        double prior = -Math.Log((1 - 0.01) / 0.01);
        AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(_engine, PromptBias, TextDim, 1, () => 0.0, () => prior);
        AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(_engine, LogScale, 1, 1, () => 0.0, () => 0.0);
    }

    /// <summary>The retrieval logits <c>[B, N, L]</c> of queries <c>[B, N, D]</c> against prompts <c>[B, L, Dl]</c>.</summary>
    public Tensor<T> Forward(Tensor<T> queries, Tensor<T> prompts)
    {
        var engine = _engine;
        var ops = MathHelper.GetNumericOperations<T>();
        int b = prompts.Shape[0], l = prompts.Shape[1], n = queries.Shape[1];
        var normalized = engine.Reshape(TextEmbeddingClassifier.NormalizeRows(engine.Reshape(prompts, new[] { b * l, TextDim })),
            new[] { b, l, TextDim });
        var tokens = KMaXTransformerDecoder.Rows(TextProjection, engine.TensorMultiplyScalar(normalized, ops.FromDouble(0.5))); // [B, L, D]
        var bias = engine.Reshape(KMaXTransformerDecoder.Rows(PromptBias, normalized), new[] { b, 1, l });
        var one = new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { ops.One }));
        var inverseScale = engine.Reshape(engine.TensorExp(engine.TensorMultiplyScalar(LogScale.Forward(one), ops.FromDouble(-1.0))), new[] { 1, 1, 1 });
        var dot = engine.BatchMatMul(queries, engine.TensorPermute(tokens, new[] { 0, 2, 1 }));      // [B, N, L]
        var shape = new[] { b, n, l };
        var logits = engine.TensorAdd(engine.TensorMultiply(dot, engine.TensorBroadcastTo(inverseScale, shape)), engine.TensorBroadcastTo(bias, shape));
        var limit = ops.FromDouble(50000);
        return engine.TensorClamp(logits, ops.FromDouble(-50000), limit);
    }
}
