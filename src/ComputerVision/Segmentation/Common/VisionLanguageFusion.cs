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
/// with <c>A = (W_v LN(v) / sqrt(d_h)) (W_l LN(l))^T</c> per head, clamped to +-50000 as the reference. With a key mask
/// (<c>attention_mask_l</c>, <c>fuse_helper.py</c> <c>BiMultiHeadAttention.forward</c>) the padding tokens get -9e15 in
/// the visual update's softmax over the prompts, so they reach no visual token; the prompt update is computed for every
/// token as there (a padding token's own output is never read). In training both attention maps take the reference's
/// dropout (0.1).
/// </remarks>
internal sealed class BiAttentionFusionBlock<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly int _embed;
    private readonly int _heads;

    public BiAttentionFusionBlock(IEngine engine, List<LayerBase<T>> layers, int visualDim, int textDim, int embedDim, int heads)
    {
        if (embedDim % heads != 0) throw new ArgumentException("The fusion heads must divide the fusion width.", nameof(heads));
        _constructionEngine = engine;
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
    /// (<c>F.dropout(attn_weights_v / _l, p=0.1)</c>), the masks drawn from it. <paramref name="keyMask"/> <c>[B, L]</c>
    /// (1 valid, 0 padding; null: every token valid) hides the padding tokens from the visual update.</summary>
    public (Tensor<T> Visual, Tensor<T> Text) Forward(Tensor<T> visual, Tensor<T> text, Random? dropout = null, double rate = 0,
        Tensor<T>? keyMask = null)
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

        // attention_mask_l: -9e15 on the padding keys of the visual update only (attn_weights_l is taken before it).
        var visualScores = keyMask is null ? scores : engine.TensorAdd(scores, PromptTokens<T>.KeyBias(engine, keyMask, _heads, s));
        var toVisual = engine.BatchMatMul(Drop(engine.Softmax(visualScores, axis: 2)), textValues);          // [B*h, S, hd]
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
/// The token layout of a prompt sequence <c>[B, L, Dl]</c>: which tokens are real (the attention mask of a token-level text
/// encoder) and how the token scores become class scores (UNINEXT's positive map of the class-name caption).
/// </summary>
/// <remarks>
/// Pooled prompts (one embedding per class or expression) have no layout: every token is valid and token <c>k</c> is class
/// <c>k</c>, which is what a null <see cref="PromptTokens{T}"/> means everywhere it is accepted.
/// </remarks>
internal sealed class PromptTokens<T>
{
    /// <summary>The layout of prompts whose tokens <paramref name="mask"/> marks valid, scored per class through
    /// <paramref name="classMap"/>.</summary>
    /// <param name="mask">1 for a real token, 0 for padding, <c>[B, L]</c>.</param>
    /// <param name="classMap">The class map <c>[L, K]</c>: class <c>k</c>'s score is the average of its tokens' scores
    /// (<c>convert_grounding_to_od_logits</c>, <c>score_agg="MEAN"</c>), so column <c>k</c> holds <c>1 / n_k</c> on its
    /// <c>n_k</c> tokens; null keeps the token scores.</param>
    public PromptTokens(Tensor<T> mask, Tensor<T>? classMap)
    {
        Mask = mask ?? throw new ArgumentNullException(nameof(mask));
        if (mask.Rank != 2) throw new ArgumentException("The prompt mask is [B, L].", nameof(mask));
        if (classMap is not null && (classMap.Rank != 2 || classMap.Shape[0] != mask.Shape[1]))
            throw new ArgumentException($"The class map must be [{mask.Shape[1]}, K].", nameof(classMap));
        ClassMap = classMap;
    }

    /// <summary>1 for a real token, 0 for padding, <c>[B, L]</c>.</summary>
    public Tensor<T> Mask { get; }

    /// <summary>The token-to-class averaging map <c>[L, K]</c>, or null for per-token scores.</summary>
    public Tensor<T>? ClassMap { get; }

    /// <summary>
    /// <c>agg_lang_feat</c>: the average of the valid tokens of <paramref name="prompts"/> <c>[B, L, D]</c>, <c>[B, 1, D]</c>
    /// (every token when <paramref name="tokens"/> is null).
    /// </summary>
    internal static Tensor<T> Pool(IEngine engine, Tensor<T> prompts, PromptTokens<T>? tokens)
    {
        if (tokens is null) return engine.ReduceMean(prompts, new[] { 1 }, true);
        int b = prompts.Shape[0], l = prompts.Shape[1], d = prompts.Shape[2];
        var mask = engine.Reshape(tokens.Mask, new[] { b, l, 1 });
        var sum = engine.ReduceSum(engine.TensorMultiply(prompts, engine.TensorBroadcastTo(mask, new[] { b, l, d })), new[] { 1 }, true);
        var count = engine.ReduceSum(mask, new[] { 1 }, true);                                             // [B, 1, 1]
        return engine.TensorDivide(sum, engine.TensorBroadcastTo(count, new[] { b, 1, d }));
    }

    /// <summary>The class scores <c>[B, N, K]</c> of the token scores <paramref name="logits"/> <c>[B, N, L]</c> (unchanged
    /// without a class map).</summary>
    internal static Tensor<T> ToClasses(IEngine engine, Tensor<T> logits, PromptTokens<T>? tokens)
    {
        var map = tokens?.ClassMap;
        if (map is null) return logits;
        int b = logits.Shape[0], n = logits.Shape[1], l = logits.Shape[2], k = map.Shape[1];
        if (map.Shape[0] != l) throw new ArgumentException($"The class map covers {map.Shape[0]} tokens; the scores {l}.", nameof(logits));
        return engine.Reshape(engine.TensorMatMul(engine.Reshape(logits, new[] { b * n, l }), map), new[] { b, n, k });
    }

    /// <summary>The additive attention bias <c>[B·heads, queries, L]</c> of a key mask <c>[B, L]</c>: 0 on valid keys and
    /// -9e15 on padding (<c>attention_mask.masked_fill(attention_mask == 0, -9e15)</c>; -infinity where T cannot hold it).</summary>
    [AiDotNet.Attributes.ScalarKernel("The host key-mask bias is built once per forward from the [B, L] mask.")]
    internal static Tensor<T> KeyBias(IEngine engine, Tensor<T> mask, int heads, int queries)
    {
        int b = mask.Shape[0], l = mask.Shape[1];
        var values = mask.Cast<double>().ToArray();
        var bias = new double[values.Length];
        for (int i = 0; i < values.Length; i++) bias[i] = values[i] > 0.5 ? 0.0 : -9e15;
        var keys = new Tensor<double>(bias, new[] { b, 1, 1, l }).Cast<T>();
        return engine.Reshape(engine.TensorBroadcastTo(keys, new[] { b, heads, queries, l }), new[] { b * heads, queries, l });
    }
}

/// <summary>
/// UNINEXT's retrieval head (<c>VL_Align</c>, MasterBin-IIAU/UNINEXT <c>uninext/models/deformable_detr/deformable_detr.py</c>,
/// GLIP's dot-product token head): each query's score for each prompt is the dot product of the query with the projected
/// L2-normalized prompt embedding, divided by <c>exp(log_scale)</c>, plus a prompt bias <c>e . bias_lang + bias0</c>.
/// </summary>
internal sealed class PromptRetrievalHead<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    public PromptRetrievalHead(IEngine engine, List<ILayer<T>> layers, int dim, int textDim)
    {
        _constructionEngine = engine;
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
        // The reference has one scalar and no bias. TorchParameters.Linear also initializes a bias.
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            LogScale.Forward(new Tensor<T>(new[] { 1, 1 }));
        var scale = LogScale.GetWeights();
        scale.AsWritableSpan().Fill(MathHelper.GetNumericOperations<T>().Zero);
        scale.IncrementVersion();
        _engine.InvalidatePersistentTensor(scale);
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
