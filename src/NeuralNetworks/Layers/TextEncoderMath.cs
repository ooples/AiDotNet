using AiDotNet.Initialization;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>The attention and dropout arithmetic the CLIP and T5 text encoders share, on the tape.</summary>
internal static class TextEncoderMath<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    // Two masks can overlap. In Half, two penalties and a bounded score still fit within ±65504.
    private static readonly double MaskPenalty = typeof(T) == typeof(Half) ? -24576.0 : -1e9;

    internal static Tensor<T> BoundMaskedLogits(IEngine engine, Tensor<T> scores) =>
        typeof(T) == typeof(Half)
            ? engine.TensorClamp(scores, NumOps.FromDouble(-4096), NumOps.FromDouble(4096))
            : scores;

    /// <summary>
    /// <c>dropout(softmax(scale · q kᵀ + bias)) v</c> over <paramref name="heads"/> heads. The projections are
    /// <c>[batch · length, heads · headWidth]</c>; <paramref name="bias"/> broadcasts to
    /// <c>[batch, heads, length, length]</c>. Returns <c>[batch · length, heads · headWidth]</c>.
    /// </summary>
    public static Tensor<T> Attend(IEngine engine, Tensor<T> query, Tensor<T> key, Tensor<T> value, int batch, int length,
        int heads, int headWidth, double scale, Tensor<T>? bias, double dropout, Random random)
    {
        Tensor<T> Heads(Tensor<T> x) => engine.TensorPermute(
            engine.Reshape(x, new[] { batch, length, heads, headWidth }), new[] { 0, 2, 1, 3 });
        var q = Heads(query);
        if (scale != 1.0) q = engine.TensorMultiplyScalar(q, NumOps.FromDouble(scale));
        var scores = engine.TensorMatMul(q, engine.TensorPermute(Heads(key), new[] { 0, 1, 3, 2 }));             // [B, H, S, S]
        if (bias is not null) scores = engine.TensorAdd(BoundMaskedLogits(engine, scores), bias);
        var weights = Dropout(engine, engine.TensorSoftmax(scores, axis: 3), dropout, random);
        var context = engine.TensorMatMul(weights, Heads(value));                                                // [B, H, S, d]
        return engine.Reshape(engine.TensorPermute(context, new[] { 0, 2, 1, 3 }), new[] { batch * length, heads * headWidth });
    }

    /// <summary>Projections <c>[batch · length, heads · headWidth]</c> as <c>[batch, heads, length, headWidth]</c>.</summary>
    public static Tensor<T> SplitHeads(IEngine engine, Tensor<T> x, int batch, int heads) => engine.TensorPermute(
        engine.Reshape(x, new[] { batch, x.Shape[0] / batch, heads, x.Shape[1] / heads }), new[] { 0, 2, 1, 3 });

    /// <summary><c>dropout(softmax(scale · q kᵀ + bias)) v</c> of queries <c>[batch, heads, length, headWidth]</c> over a memory
    /// of any length. Returns <c>[batch · length, heads · headWidth]</c>.</summary>
    public static Tensor<T> AttendTo(IEngine engine, Tensor<T> query, AttentionMemory<T> memory, double scale, Tensor<T>? bias, double dropout, Random random)
    {
        if (scale != 1.0) query = engine.TensorMultiplyScalar(query, NumOps.FromDouble(scale));
        var scores = engine.TensorMatMul(query, engine.TensorPermute(memory.Key, new[] { 0, 1, 3, 2 }));
        if (bias is not null) scores = engine.TensorAdd(BoundMaskedLogits(engine, scores), bias);
        var context = engine.TensorMatMul(Dropout(engine, engine.TensorSoftmax(scores, axis: 3), dropout, random), memory.Value);
        return engine.Reshape(engine.TensorPermute(context, new[] { 0, 2, 1, 3 }),
            new[] { query.Shape[0] * query.Shape[2], query.Shape[1] * query.Shape[3] });
    }

    /// <summary>Inverted dropout; a rate of zero returns <paramref name="x"/>.</summary>
    public static Tensor<T> Dropout(IEngine engine, Tensor<T> x, double rate, Random random) => rate <= 0.0
        ? x
        : engine.TensorMultiply(x, AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(x._shape, random, rate));

    /// <summary>
    /// The attention mask <c>[batch, length]</c> (nonzero = real token) as a score bias <c>[batch, 1, 1, length]</c>, or
    /// null when it hides nothing.
    /// </summary>
    public static Tensor<T>? PaddingBias(Tensor<T>? attentionMask, int batch, int length)
    {
        if (attentionMask is null) return null;
        if (attentionMask.Length != (long)batch * length)
            throw new ArgumentException(
                $"The attention mask holds {attentionMask.Length} values; the token ids are [{batch}, {length}].", nameof(attentionMask));
        if (!HidesAny(attentionMask)) return null;
        var bias = Array.ConvertAll(attentionMask.Cast<double>().ToArray(), value => value == 0.0 ? MaskPenalty : 0.0);
        return new Tensor<double>(bias, new[] { batch, 1, 1, length }).Cast<T>();
    }

    /// <summary>Whether an attention mask (nonzero = real token) has a zero.</summary>
    public static bool HidesAny(Tensor<T> attentionMask) => Array.IndexOf(attentionMask.Cast<double>().ToArray(), 0.0) >= 0;

    /// <summary>The bias <c>[length, length]</c> that hides every later position from each query.</summary>
    public static Tensor<T> CausalBias(int length)
    {
        var values = new T[length * length];
        var blocked = NumOps.FromDouble(MaskPenalty);
        for (int i = 0; i + 1 < length; i++) values.AsSpan(i * length + i + 1, length - i - 1).Fill(blocked);
        return new Tensor<T>(values, new[] { length, length });
    }

    /// <summary>
    /// A dense layer whose weights are drawn from N(0, <paramref name="std"/>²) when first used. With
    /// <paramref name="bias"/> false it also serves as a lookup table: its weights are <c>[rows, columns]</c>.
    /// </summary>
    public static DenseLayer<T> Dense(int inputs, int outputs, double std, bool bias) =>
        Dense(inputs, outputs, new NormalInitializationStrategy<T>(0.0, std), bias);

    /// <summary>A dense layer whose weights <paramref name="initialization"/> draws when first used.</summary>
    public static DenseLayer<T> Dense(int inputs, int outputs, IInitializationStrategy<T> initialization, bool bias)
    {
        var layer = new DenseLayer<T>(outputs, (IActivationFunction<T>)new ActivationFunctions.IdentityActivation<T>(),
            initialization, bias ? BiasMode.Always : BiasMode.Never);
        // The shape is known here, so the parameter count is right before the weights exist.
        layer.ResolveShapesOnly(new[] { inputs });
        return layer;
    }

    /// <summary>Copies a torch <c>nn.Linear</c> (<c>weight [out, in]</c>) into <paramref name="layer"/>.</summary>
    public static void LoadLinear(IEngine engine, DenseLayer<T> layer, int inputs, int outputs,
        AiDotNet.ModelLoading.TorchTensorSource source, string name)
    {
        var weights = layer.GetWeights();
        source.CopyTransposedTo($"{name}.weight", outputs, inputs, weights);
        engine.InvalidatePersistentTensor(weights);
        if (!layer.UseBias) return;
        var biases = layer.GetBiases();
        source.CopyTo($"{name}.bias", new[] { outputs }, biases);
        engine.InvalidatePersistentTensor(biases);
    }

    /// <summary>Copies a torch <c>nn.Embedding</c> (<c>[rows, columns]</c>) into the table <paramref name="layer"/>.</summary>
    public static void LoadTable(IEngine engine, DenseLayer<T> layer, int rows, int columns,
        AiDotNet.ModelLoading.TorchTensorSource source, string name)
    {
        var weights = layer.GetWeights();
        source.CopyTo(name, new[] { rows, columns }, weights);
        engine.InvalidatePersistentTensor(weights);
    }

    /// <summary>The rows of the table <paramref name="layer"/> at <paramref name="ids"/>: <c>[ids, columns]</c>.</summary>
    public static Tensor<T> Lookup(IEngine engine, DenseLayer<T> layer, Tensor<T> ids) =>
        engine.TensorEmbeddingLookupFromFloatIndices(layer.GetWeights(), engine.Reshape(ids, new[] { ids.Length }));
}
