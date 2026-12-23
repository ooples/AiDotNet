using AiDotNet.ActivationFunctions;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>The keys and values of the positions a <see cref="VoiceCraftNetwork{T}"/> has read, per layer.</summary>
internal sealed class VoiceCraftCache<T>
{
    internal readonly List<(Tensor<T> Keys, Tensor<T> Values)?> Layers = new();

    /// <summary>Positions read so far.</summary>
    public int Length { get; internal set; }
}

/// <summary>
/// VoiceCraft's Transformer decoder (Peng et al. 2024, §3.3 and §5.1): phone embeddings, then rows of codec codes whose
/// codebook embeddings are summed, sinusoidal positions, causal self-attention layers, and one two-layer MLP head per
/// codebook.
/// </summary>
/// <remarks>
/// This library's own choices, which the paper leaves open: pre-norm layers with a final layer norm, ReLU in the
/// feed-forward blocks and the heads, separate positions for the phones and the codes (counted from 0 in each), a learnable
/// embedding per mask token, and the embeddings not scaled.
/// </remarks>
internal sealed class VoiceCraftNetwork<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private sealed record Layer(LayerNormalizationLayer<T> AttentionNorm, DenseLayer<T> Query, DenseLayer<T> Key, DenseLayer<T> Value,
        DenseLayer<T> Output, LayerNormalizationLayer<T> FeedForwardNorm, DenseLayer<T> Up, DenseLayer<T> Down);

    private readonly IEngine _engine;
    private readonly VoiceCraftOptions _o;
    private readonly List<LayerBase<T>> _layers = new();
    private readonly EmbeddingLayer<T> _phones;
    private readonly EmbeddingLayer<T>[] _codes;
    private readonly EmbeddingLayer<T> _masks;
    private readonly List<Layer> _blocks = new();
    private readonly LayerNormalizationLayer<T> _finalNorm;
    private readonly (DenseLayer<T> Hidden, DenseLayer<T> Logits)[] _heads;

    public VoiceCraftNetwork(IEngine engine, VoiceCraftOptions options)
    {
        _engine = engine;
        _o = options;
        int d = options.HiddenDim, vocabulary = options.CodebookSize + 3;
        _phones = Add(new EmbeddingLayer<T>(options.VocabSize, d));
        _codes = Enumerable.Range(0, options.Codebooks).Select(_ => Add(new EmbeddingLayer<T>(vocabulary, d))).ToArray();
        _masks = Add(new EmbeddingLayer<T>(options.MaxSpans, d));
        for (int i = 0; i < options.NumDecoderLayers; i++)
            _blocks.Add(new Layer(Add(new LayerNormalizationLayer<T>(d, 1e-5)), Linear(d), Linear(d), Linear(d), Linear(d),
                Add(new LayerNormalizationLayer<T>(d, 1e-5)), Linear(options.FeedForwardDim), Linear(d)));
        _finalNorm = Add(new LayerNormalizationLayer<T>(d, 1e-5));
        _heads = Enumerable.Range(0, options.Codebooks)
            .Select(_ => (Linear(options.ResolvedHeadHiddenDim), Linear(vocabulary))).ToArray();
    }

    /// <summary>Every layer, for the parameter walk.</summary>
    public IReadOnlyList<LayerBase<T>> Layers => _layers;

    private TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
    {
        _layers.Add(layer);
        return layer;
    }

    private DenseLayer<T> Linear(int outputs) => Add(new DenseLayer<T>(outputs, new IdentityActivation<T>() as IActivationFunction<T>));

    private static Tensor<T> Ids(IReadOnlyList<int> ids) =>
        new Tensor<int>(ids.ToArray(), new[] { ids.Count }).Cast<T>();

    /// <summary>The embeddings <c>[phones, width]</c> of phones, at positions from <paramref name="first"/>.</summary>
    public Tensor<T> EmbedPhones(IReadOnlyList<int> phones, int first) =>
        _engine.TensorAdd(_phones.Forward(Ids(phones)), Positions(first, phones.Count));

    /// <summary>The embeddings <c>[rows, width]</c> of rows of codes (a mask row holds −1 − m), at positions from
    /// <paramref name="first"/>: a code row sums its codebooks' embeddings, a mask row is its mask token's embedding.</summary>
    public Tensor<T> EmbedRows(IReadOnlyList<int[]> rows, int first)
    {
        int count = rows.Count, k = _o.Codebooks;
        var isMask = new T[count];
        var maskIds = new int[count];
        for (int r = 0; r < count; r++)
            if (VoiceCraftArrangement.IsMask(rows[r]))
            {
                isMask[r] = NumOps.One;
                maskIds[r] = VoiceCraftArrangement.MaskIndex(rows[r]);
            }
        Tensor<T>? sum = null;
        for (int c = 0; c < k; c++)
        {
            var ids = new int[count];
            for (int r = 0; r < count; r++) ids[r] = VoiceCraftArrangement.IsMask(rows[r]) ? 0 : rows[r][c];
            var e = _codes[c].Forward(Ids(ids));
            sum = sum is null ? e : _engine.TensorAdd(sum, e);
        }
        var codes = sum ?? throw new InvalidOperationException("VoiceCraft has no codebooks.");
        var indicator = _engine.TensorBroadcastTo(new Tensor<T>(isMask, new[] { count, 1 }), new[] { count, _o.HiddenDim });
        var keep = _engine.TensorSubtract(Tensor<T>.CreateDefault(new[] { count, _o.HiddenDim }, NumOps.One), indicator);
        var mixed = _engine.TensorAdd(_engine.TensorMultiply(codes, keep), _engine.TensorMultiply(_masks.Forward(Ids(maskIds)), indicator));
        return _engine.TensorAdd(mixed, Positions(first, count));
    }

    // Vaswani et al.'s sinusoidal positions: sin(p / 10000^(2i/d)) and cos(p / 10000^(2i/d)) in alternate dimensions.
    private Tensor<T> Positions(int first, int count)
    {
        int d = _o.HiddenDim;
        var values = new T[count * d];
        for (int p = 0; p < count; p++)
            for (int i = 0; i < d / 2; i++)
            {
                double angle = (first + p) / Math.Pow(10000.0, 2.0 * i / d);
                values[p * d + 2 * i] = NumOps.FromDouble(Math.Sin(angle));
                values[p * d + 2 * i + 1] = NumOps.FromDouble(Math.Cos(angle));
            }
        return new Tensor<T>(values, new[] { count, d });
    }

    /// <summary>The decoder on input embeddings <c>[length, width]</c> after the positions <paramref name="cache"/> holds
    /// (null: none, nothing kept): the final hidden states <c>[length, width]</c>.</summary>
    public Tensor<T> Forward(Tensor<T> x, VoiceCraftCache<T>? cache)
    {
        int length = x.Shape[0], past = cache?.Length ?? 0, total = past + length, d = _o.HiddenDim;
        int heads = _o.NumHeads, width = d / heads;
        var bias = new T[length * total];
        var blocked = NumOps.FromDouble(typeof(T) == typeof(float) ? float.MinValue : double.MinValue);
        for (int q = 0; q < length; q++)
            for (int k = past + q + 1; k < total; k++) bias[q * total + k] = blocked;
        var mask = _engine.TensorBroadcastTo(new Tensor<T>(bias, new[] { 1, length, total }), new[] { heads, length, total });
        if (cache is not null)
            while (cache.Layers.Count < _blocks.Count) cache.Layers.Add(null);
        Tensor<T> Split(Tensor<T> y, int positions) =>
            _engine.TensorPermute(_engine.Reshape(y, new[] { positions, heads, width }), new[] { 1, 0, 2 });
        for (int i = 0; i < _blocks.Count; i++)
        {
            var b = _blocks[i];
            var normed = b.AttentionNorm.Forward(x);
            var q = Split(b.Query.Forward(normed), length);
            var key = Split(b.Key.Forward(normed), length);
            var value = Split(b.Value.Forward(normed), length);
            if (cache is not null)
            {
                if (cache.Layers[i] is { } held)
                {
                    key = _engine.TensorConcatenate(new[] { held.Keys, key }, 1);
                    value = _engine.TensorConcatenate(new[] { held.Values, value }, 1);
                }
                cache.Layers[i] = (key, value);
            }
            var scores = _engine.TensorMultiplyScalar(_engine.BatchMatMul(q, _engine.TensorPermute(key, new[] { 0, 2, 1 })),
                NumOps.FromDouble(1.0 / Math.Sqrt(width)));
            var attention = _engine.Softmax(_engine.TensorAdd(scores, mask), axis: 2);
            var context = _engine.Reshape(_engine.TensorPermute(_engine.BatchMatMul(attention, value), new[] { 1, 0, 2 }), new[] { length, d });
            x = _engine.TensorAdd(x, b.Output.Forward(context));
            x = _engine.TensorAdd(x, b.Down.Forward(_engine.ReLU(b.Up.Forward(b.FeedForwardNorm.Forward(x)))));
        }
        if (cache is not null) cache.Length = total;
        return _finalNorm.Forward(x);
    }

    /// <summary>The logits <c>[length, codebookSize + 3]</c> of codebook <paramref name="codebook"/> from hidden states.</summary>
    public Tensor<T> Logits(Tensor<T> hidden, int codebook)
    {
        var (h, logits) = _heads[codebook];
        return logits.Forward(_engine.ReLU(h.Forward(hidden)));
    }
}
