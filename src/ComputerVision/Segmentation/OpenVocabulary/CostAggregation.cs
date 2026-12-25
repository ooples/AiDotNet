using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>
/// The class-aggregation layer of CAT-Seg (Cho et al. 2024, <c>ClassTransformerLayer</c>), which SED (Xie et al. 2024)
/// reuses in its decoder: the cost embeddings of every class at one pixel attend to each other through linear
/// attention whose queries and keys see the text guidance.
/// </summary>
/// <remarks>
/// <para>On cost embeddings <c>[B, T, C, H, W]</c> (T classes): average-pool each class's map by the pooling size, treat
/// the T classes at each pooled pixel as a sequence, add <c>LinearAttention(LN(x), guidance)</c> and
/// <c>MLP(LN(x))</c> (<c>Linear(C, 4C) -> ReLU -> Linear(4C, C)</c>), resize back bilinearly with
/// <c>align_corners=True</c> and add to the input.</para>
/// <para>CAT-Seg pads the class sequence to <c>pad_len</c> (256) with learned padding tokens (and padding guidance), so
/// the linear attention always normalizes over the same length; SED has no padding (<c>padLength</c> 0). Linear
/// attention is <c>phi(Q) (phi(K)^T V) / (phi(Q) . sum phi(K) + 1e-6)</c> with <c>phi = elu + 1</c> (Katharopoulos et
/// al. 2020).</para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class ClassAggregationLayer<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    internal ClassAggregationLayer(OpenVocabLayerFactory<T> factory, int hidden, int guidance, int heads, int pooling, int padLength)
    {
        if (factory is null) throw new ArgumentNullException(nameof(factory));
        if (hidden % heads != 0) throw new ArgumentException("The hidden width must divide by the head count.", nameof(heads));
        _constructionEngine = factory.Engine;
        Hidden = hidden; GuidanceDim = guidance; Heads = heads; Pooling = pooling; PadLength = padLength;
        Query = factory.Linear(hidden + guidance, hidden);
        Key = factory.Linear(hidden + guidance, hidden);
        Value = factory.Linear(hidden, hidden);
        Fc1 = factory.Linear(hidden, 4 * hidden);
        Fc2 = factory.Linear(4 * hidden, hidden);
        Norm1 = factory.LayerNorm(hidden, 1e-5);
        Norm2 = factory.LayerNorm(hidden, 1e-5);
        if (padLength > 0)
        {
            PaddingTokens = factory.Table(hidden, 0.0);
            if (guidance > 0) PaddingGuidance = factory.Table(guidance, 0.0);
        }
    }

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    internal int Hidden { get; }
    internal int GuidanceDim { get; }
    internal int Heads { get; }
    internal int Pooling { get; }
    internal int PadLength { get; }
    internal DenseLayer<T> Query { get; private set; }
    internal DenseLayer<T> Key { get; private set; }
    internal DenseLayer<T> Value { get; private set; }
    internal DenseLayer<T> Fc1 { get; private set; }
    internal DenseLayer<T> Fc2 { get; private set; }
    internal LayerNormalizationLayer<T> Norm1 { get; private set; }
    internal LayerNormalizationLayer<T> Norm2 { get; private set; }
    internal BiasFreeLinearLayer<T>? PaddingTokens { get; private set; }
    internal BiasFreeLinearLayer<T>? PaddingGuidance { get; private set; }

    /// <summary>The layer's parameters.</summary>
    internal static long ParameterCount(int hidden, int guidance, int padLength)
    {
        long h = hidden, g = guidance;
        long total = 2 * ((h + g) * h + h) + (h * h + h) + (h * 4 * h + 4 * h) + (4 * h * h + h) + 4 * h;
        if (padLength > 0) total += h + g;
        return total;
    }

    /// <summary>
    /// Loads the layer from a PyTorch state dict under <paramref name="prefix"/> (a <c>ClassTransformerLayer</c>:
    /// <c>attention.q/k/v</c>, <c>MLP.0</c>, <c>MLP.2</c>, <c>norm1</c>, <c>norm2</c>, and CAT-Seg's
    /// <c>padding_tokens</c> and <c>padding_guidance</c>).
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        int h = Hidden, g = GuidanceDim;
        TorchParameters.Linear(_engine, Query, h + g, h, source, prefix + "attention.q.weight", prefix + "attention.q.bias");
        TorchParameters.Linear(_engine, Key, h + g, h, source, prefix + "attention.k.weight", prefix + "attention.k.bias");
        TorchParameters.Linear(_engine, Value, h, h, source, prefix + "attention.v.weight", prefix + "attention.v.bias");
        TorchParameters.Linear(_engine, Fc1, h, 4 * h, source, prefix + "MLP.0.weight", prefix + "MLP.0.bias");
        TorchParameters.Linear(_engine, Fc2, 4 * h, h, source, prefix + "MLP.2.weight", prefix + "MLP.2.bias");
        TorchParameters.LayerNorm(_engine, Norm1, source, prefix + "norm1.weight", prefix + "norm1.bias");
        TorchParameters.LayerNorm(_engine, Norm2, source, prefix + "norm2.weight", prefix + "norm2.bias");
        if (PaddingTokens is not null) TorchParameters.Linear(PaddingTokens, 1, h, source, prefix + "padding_tokens", new[] { 1, 1, h });
        if (PaddingGuidance is not null) TorchParameters.Linear(PaddingGuidance, 1, g, source, prefix + "padding_guidance", new[] { 1, 1, g });
    }

    /// <summary>The layer on cost embeddings <c>[B, T, C, H, W]</c> with text guidance <c>[B, T, G]</c> (or none).</summary>
    internal Tensor<T> Forward(Tensor<T> x, Tensor<T>? guidance)
    {
        var engine = AiDotNetEngine.Current;
        int b = x.Shape[0], t = x.Shape[1], c = x.Shape[2], h = x.Shape[3], w = x.Shape[4];
        var pooled = engine.Reshape(x, new[] { b * t, c, h, w });
        if (Pooling > 1) pooled = engine.AvgPool2D(pooled, new[] { Pooling, Pooling }, new[] { Pooling, Pooling });
        int ph = pooled.Shape[2], pw = pooled.Shape[3];
        var sequence = engine.Reshape(pooled, new[] { b, t, c, ph, pw });
        int length = t;
        if (PaddingTokens is not null && t < PadLength)
        {
            var padding = engine.TensorBroadcastTo(OpenVocabOps.Table(PaddingTokens, 1, 1, c, 1, 1), new[] { b, PadLength - t, c, ph, pw });
            sequence = engine.TensorConcatenate(new[] { sequence, padding }, 1);
            length = PadLength;
        }
        // [B, L, C, h, w] -> [(B h w), L, C]
        var tokens = engine.Reshape(engine.TensorPermute(sequence, new[] { 0, 3, 4, 1, 2 }), new[] { b * ph * pw, length, c });
        Tensor<T>? g = null;
        if (guidance is not null)
        {
            if (PaddingGuidance is not null && t < PadLength)
            {
                var padding = engine.TensorBroadcastTo(OpenVocabOps.Table(PaddingGuidance, 1, 1, GuidanceDim), new[] { b, PadLength - t, GuidanceDim });
                guidance = engine.TensorConcatenate(new[] { guidance, padding }, 1);
            }
            g = engine.Reshape(engine.TensorBroadcastTo(engine.Reshape(guidance, new[] { b, 1, length, GuidanceDim }),
                new[] { b, ph * pw, length, GuidanceDim }), new[] { b * ph * pw, length, GuidanceDim });
        }

        tokens = engine.TensorAdd(tokens, Attend(OpenVocabOps.Rows(Norm1, tokens), g));
        var mlp = OpenVocabOps.Rows(Fc2, engine.ReLU(OpenVocabOps.Rows(Fc1, OpenVocabOps.Rows(Norm2, tokens))));
        tokens = engine.TensorAdd(tokens, mlp);

        // [(B h w), L, C] -> [(B L), C, h, w], resized back, the padding dropped.
        var maps = engine.Reshape(engine.TensorPermute(engine.Reshape(tokens, new[] { b, ph, pw, length, c }), new[] { 0, 3, 4, 1, 2 }),
            new[] { b * length, c, ph, pw });
        maps = engine.Interpolate(maps, new[] { h, w }, InterpolateMode.Bilinear, true);
        var result = engine.Reshape(maps, new[] { b, length, c, h, w });
        if (length != t) result = engine.TensorNarrow(result, 1, 0, t);
        return engine.TensorAdd(x, result);
    }

    private Tensor<T> Attend(Tensor<T> x, Tensor<T>? guidance)
    {
        var engine = AiDotNetEngine.Current;
        var qk = guidance is null ? x : engine.TensorConcatenate(new[] { x, guidance }, 2);
        var q = OpenVocabOps.Rows(Query, qk);
        var k = OpenVocabOps.Rows(Key, qk);
        var v = OpenVocabOps.Rows(Value, x);
        return LinearAttention(q, k, v, Heads);
    }

    /// <summary>Multi-head linear attention of <c>[N, L, H * D]</c> queries, keys and values (CAT-Seg's
    /// <c>LinearAttention</c>, eps 1e-6).</summary>
    internal static Tensor<T> LinearAttention(Tensor<T> queries, Tensor<T> keys, Tensor<T> values, int heads)
    {
        var engine = AiDotNetEngine.Current;
        int n = queries.Shape[0], l = queries.Shape[1], s = keys.Shape[1], width = queries.Shape[2], d = width / heads;
        int dv = values.Shape[2] / heads;
        Tensor<T> Heads(Tensor<T> x, int length, int dim)
            => engine.Reshape(engine.TensorPermute(engine.Reshape(x, new[] { n, length, heads, dim }), new[] { 0, 2, 1, 3 }),
                new[] { n * heads, length, dim });
        var one = NumOps.One;
        var q = Heads(engine.TensorAddScalar(engine.ELU(queries, 1.0), one), l, d);                // [NH, L, D]
        var k = Heads(engine.TensorAddScalar(engine.ELU(keys, 1.0), one), s, d);                   // [NH, S, D]
        // values / S, then the result * S: the reference's fp16 guard, kept for identical rounding.
        var v = Heads(engine.TensorMultiplyScalar(values, NumOps.FromDouble(1.0 / s)), s, dv);       // [NH, S, V]
        var kv = engine.BatchMatMul(engine.TensorPermute(k, new[] { 0, 2, 1 }), v);                 // [NH, D, V]
        var kSum = engine.ReduceSum(k, new[] { 1 }, true);                                            // [NH, 1, D]
        var z = engine.ReduceSum(OpenVocabOps.MultiplyBroadcast(q, kSum), new[] { 2 }, true);       // [NH, L, 1]
        z = engine.TensorReciprocal(engine.TensorAddScalar(z, NumOps.FromDouble(1e-6)));
        var outputs = engine.BatchMatMul(q, kv);                                                      // [NH, L, V]
        outputs = engine.TensorMultiplyScalar(OpenVocabOps.MultiplyBroadcast(outputs, z), NumOps.FromDouble(s));
        return engine.Reshape(engine.TensorPermute(engine.Reshape(outputs, new[] { n, heads, l, dv }), new[] { 0, 2, 1, 3 }),
            new[] { n, l, heads * dv });
    }
}

/// <summary>CAT-Seg's and SED's <c>DoubleConv</c>: two (3x3 bias-free convolution, GroupNorm(mid / 16), ReLU) units.</summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class GuidedDoubleConv<T>
{
    internal GuidedDoubleConv(OpenVocabLayerFactory<T> factory, int inputs, int outputs)
    {
        if (factory is null) throw new ArgumentNullException(nameof(factory));
        if (outputs < 16) throw new ArgumentException("DoubleConv's GroupNorm needs at least 16 channels (one group).", nameof(outputs));
        Inputs = inputs;
        Outputs = outputs;
        Conv1 = factory.Conv(inputs, outputs, 3, 1, 1, bias: false);
        Norm1 = factory.GroupNorm(outputs / 16, outputs);
        Conv2 = factory.Conv(outputs, outputs, 3, 1, 1, bias: false);
        Norm2 = factory.GroupNorm(outputs / 16, outputs);
    }

    internal int Inputs { get; }
    internal int Outputs { get; }
    internal ConvolutionalLayer<T> Conv1 { get; private set; }
    internal GroupNormalizationLayer<T> Norm1 { get; private set; }
    internal ConvolutionalLayer<T> Conv2 { get; private set; }
    internal GroupNormalizationLayer<T> Norm2 { get; private set; }

    internal static long ParameterCount(int inputs, int outputs) => 9L * inputs * outputs + 9L * outputs * outputs + 4L * outputs;

    /// <summary>Loads <c>DoubleConv.double_conv</c> (<c>0</c> and <c>3</c> the bias-free convolutions, <c>1</c> and
    /// <c>4</c> the GroupNorms) from a PyTorch state dict under <paramref name="prefix"/>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        int inputs = Inputs, outputs = Outputs;
        TorchParameters.Conv2d(Conv1, source, prefix + "0.weight", new[] { outputs, inputs, 3, 3 }, null);
        Norm1.LoadAffine(source, prefix + "1.weight", prefix + "1.bias");
        TorchParameters.Conv2d(Conv2, source, prefix + "3.weight", new[] { outputs, outputs, 3, 3 }, null);
        Norm2.LoadAffine(source, prefix + "4.weight", prefix + "4.bias");
    }

    internal Tensor<T> Forward(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        x = engine.ReLU(Norm1.Forward(Conv1.Forward(x)));
        return engine.ReLU(Norm2.Forward(Conv2.Forward(x)));
    }
}

/// <summary>The cost volume of CAT-Seg and SED.</summary>
internal static class CostVolume
{
    /// <summary>
    /// <c>einsum('bchw, btpc -> bpthw')</c> of L2-normalized image embeddings <c>[B, C, H, W]</c> and text embeddings
    /// <c>[T, P, C]</c> (the same for every image), returned as <c>[B, T, P, H, W]</c>.
    /// </summary>
    internal static Tensor<T> Correlation<T>(Tensor<T> image, Tensor<T> text)
    {
        var engine = AiDotNetEngine.Current;
        int b = image.Shape[0], c = image.Shape[1], h = image.Shape[2], w = image.Shape[3], t = text.Shape[0], p = text.Shape[1];
        var pixels = engine.Reshape(OpenVocabOps.Normalize(image, 1), new[] { b, c, h * w });
        var rows = engine.TensorBroadcastTo(engine.Reshape(OpenVocabOps.Normalize(text, 2), new[] { 1, t * p, c }), new[] { b, t * p, c });
        return engine.Reshape(engine.TensorMatMul(rows, pixels), new[] { b, t, p, h, w });
    }

    /// <summary>The text guidance: each class's embedding averaged over the prompts and renormalized, <c>[T, C]</c>.</summary>
    internal static Tensor<T> MeanText<T>(Tensor<T> text)
    {
        var engine = AiDotNetEngine.Current;
        var mean = engine.ReduceMean(OpenVocabOps.Normalize(text, 2), new[] { 1 }, false);
        // text / text.norm(): the reference divides without an epsilon.
        var norm = engine.TensorSqrt(engine.ReduceSum(engine.TensorMultiply(mean, mean), new[] { 1 }, true));
        return engine.TensorDivide(mean, engine.TensorBroadcastTo(norm, mean.Shape.ToArray()));
    }
}
