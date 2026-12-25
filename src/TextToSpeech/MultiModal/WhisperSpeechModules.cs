using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.TextToSpeech.MultiModal;

/// <summary>Shared pieces of WhisperSpeech's networks (collabora/WhisperSpeech <c>whisperspeech/modules.py</c>).</summary>
internal static class WhisperSpeechOps
{
    /// <summary><c>sinusoids(length, channels)</c>: sines then cosines at timescales 10000^(−k/(channels/2 − 1)).</summary>
    public static double[,] Sinusoids(int length, int channels)
    {
        int half = channels / 2;
        double increment = Math.Log(10000) / (half - 1);
        var table = new double[length, channels];
        for (int t = 0; t < length; t++)
            for (int k = 0; k < half; k++)
            {
                double scaled = t * Math.Exp(-increment * k);
                table[t, k] = Math.Sin(scaled);
                table[t, half + k] = Math.Cos(scaled);
            }
        return table;
    }

    /// <summary>Truncated normal at ±3σ (torch's <c>trunc_normal_</c>), by rejection.</summary>
    public static double TruncatedNormal(Random random, double std)
    {
        while (true)
        {
            double z = Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
            if (Math.Abs(z) <= 3) return z * std;
        }
    }
}

/// <summary>
/// WhisperSpeech's <c>MultiHeadAttention</c>: a biased query (<c>QueryHead</c>), a bias-free key, a biased value and
/// output; queries and keys each scaled by √qk_scale before the usual 1/√d; optionally rotary positions on queries and keys
/// (positions times each side's subsampling, <c>Rotary</c> base 10000); a key-value cache for generation.
/// </summary>
internal sealed class WhisperSpeechAttention<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly int _width, _heads;
    private readonly double _sqrtScale;
    private readonly bool _rope;

    public WhisperSpeechAttention(IEngine engine, List<LayerBase<T>> layers, int width, int heads, double qkScale, bool rope)
    {
        _constructionEngine = engine;
        _width = width;
        _heads = heads;
        _sqrtScale = Math.Sqrt(qkScale);
        _rope = rope;
        DenseLayer<T> Dense() { var l = new DenseLayer<T>(width, (IActivationFunction<T>)new IdentityActivation<T>()); layers.Add(l); return l; }
        Query = Dense();
        Key = new BiasFreeLinearLayer<T>(width, width);
        layers.Add(Key);
        Value = Dense();
        Output = Dense();
    }

    public DenseLayer<T> Query { get; }
    public BiasFreeLinearLayer<T> Key { get; }
    public DenseLayer<T> Value { get; }
    public DenseLayer<T> Output { get; }

    /// <summary>Key positions are multiplied by this before the rotary embedding (the S2A decoder's cross-attention: 3).</summary>
    public int KeySubsampling { get; set; } = 1;

    /// <summary>Cached keys and values <c>[heads, positions, head width]</c> (generation).</summary>
    public sealed class Cache
    {
        public Tensor<T>? Keys, Values;
    }

    private Tensor<T> Heads(Tensor<T> x, int[] positions, bool rope, int subsampling)
    {
        int length = x.Shape[0], dk = _width / _heads;
        var h = _engine.TensorPermute(_engine.Reshape(x, new[] { length, _heads, dk }), new[] { 1, 0, 2 });   // [H, L, dk]
        if (!rope) return h;
        // Rotary: inv_freq 10000^(−2i/dk), angles position · inv_freq duplicated for both halves; x·cos + rotate_half(x)·sin.
        int half = dk / 2;
        var cosValues = new double[length * dk];
        var sinValues = new double[length * dk];
        for (int t = 0; t < length; t++)
            for (int i = 0; i < half; i++)
            {
                double angle = positions[t] * (double)subsampling * (1.0 / Math.Pow(10000, 2.0 * i / dk));
                cosValues[t * dk + i] = cosValues[t * dk + i + half] = Math.Cos(angle);
                sinValues[t * dk + i] = sinValues[t * dk + i + half] = Math.Sin(angle);
            }
        var cos = new Tensor<T>(ConversionsHelper.FromDoubles<T>(cosValues), new[] { 1, length, dk });
        var sin = new Tensor<T>(ConversionsHelper.FromDoubles<T>(sinValues), new[] { 1, length, dk });
        var shape = h.Shape.ToArray();
        var first = _engine.TensorSlice(h, new[] { 0, 0, 0 }, new[] { _heads, length, half });
        var second = _engine.TensorSlice(h, new[] { 0, 0, half }, new[] { _heads, length, half });
        var rotated = _engine.TensorConcatenate(new[] { _engine.TensorNegate(second), first }, 2);
        return _engine.TensorAdd(_engine.TensorMultiply(h, _engine.TensorBroadcastTo(cos, shape)),
            _engine.TensorMultiply(rotated, _engine.TensorBroadcastTo(sin, shape)));
    }

    /// <summary>
    /// Attention of queries <c>[L, width]</c> at <paramref name="queryPositions"/> over <paramref name="keyValueInput"/>
    /// (null with a cache that already holds the cross-attention's keys) at <paramref name="keyPositions"/>, causal when
    /// <paramref name="causal"/> (query position ≥ key position). A self-attention cache appends this input's keys.
    /// </summary>
    public Tensor<T> Forward(Tensor<T> queryInput, int[] queryPositions, Tensor<T>? keyValueInput, int[] keyPositions, bool causal, Cache? cache = null,
        bool appendToCache = true)
    {
        int length = queryInput.Shape[0], dk = _width / _heads;
        var scale = NumOps.FromDouble(_sqrtScale);
        var q = Heads(_engine.TensorMultiplyScalar(Query.Forward(queryInput), scale), queryPositions, _rope, 1);
        Tensor<T> k, v;
        if (keyValueInput is not null)
        {
            k = Heads(_engine.TensorMultiplyScalar(Key.Forward(keyValueInput), scale), keyPositions, _rope, KeySubsampling);
            v = Heads(Value.Forward(keyValueInput), keyPositions, false, 1);
            if (cache is not null)
            {
                if (appendToCache && cache.Keys is not null)
                {
                    k = _engine.TensorConcatenate(new[] { cache.Keys, k }, 1);
                    v = _engine.TensorConcatenate(new[] { cache.Values!, v }, 1);
                }
                cache.Keys = k;
                cache.Values = v;
            }
        }
        else
        {
            k = cache?.Keys ?? throw new InvalidOperationException("No keys: give the key input or a filled cache.");
            v = cache.Values!;
        }
        int keys = k.Shape[1];
        var scores = _engine.TensorMultiplyScalar(_engine.BatchMatMul(q, _engine.TensorPermute(k, new[] { 0, 2, 1 })), NumOps.FromDouble(1.0 / Math.Sqrt(dk)));
        if (causal)
        {
            // Key j is visible to the query at position p when j ≤ p (the cache's keys are positions 0 … keys − 1).
            var maskValues = new T[length * keys];
            var blocked = NumOps.FromDouble(double.NegativeInfinity);
            for (int i = 0; i < length; i++)
            {
                int visible = Math.Max(0, Math.Min(keys, queryPositions[i] + 1));
                maskValues.AsSpan(i * keys + visible, keys - visible).Fill(blocked);
            }
            var mask = new Tensor<T>(maskValues, new[] { 1, length, keys });
            scores = _engine.TensorAdd(scores, _engine.TensorBroadcastTo(mask, new[] { _heads, length, keys }));
        }
        var weights = _engine.Softmax(scores, axis: 2);
        var context = _engine.Reshape(_engine.TensorPermute(_engine.BatchMatMul(weights, v), new[] { 1, 0, 2 }), new[] { length, _width });
        return Output.Forward(context);
    }

    public void LoadTorchWeights(Func<string, double[]?> read, string prefix) => LoadTorchWeights(TorchTensorSource.From(read), prefix);

    /// <summary>Loads the same tensors from <paramref name="source"/>, each copied straight into its layer.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        TorchParameters.Linear(_engine, Query, _width, _width, source, prefix + "query.weight", prefix + "query.bias");
        TorchParameters.Linear(Key, _width, _width, source, prefix + "key.weight");
        TorchParameters.Linear(_engine, Value, _width, _width, source, prefix + "value.weight", prefix + "value.bias");
        TorchParameters.Linear(_engine, Output, _width, _width, source, prefix + "out.weight", prefix + "out.bias");
    }
}

/// <summary>WhisperSpeech's <c>ResidualAttentionBlock</c>: pre-norm self-attention, optional pre-norm cross-attention,
/// pre-norm GELU feed-forward, each residual.</summary>
internal sealed class WhisperSpeechBlock<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly int _width, _hidden;

    public WhisperSpeechBlock(IEngine engine, List<LayerBase<T>> layers, int width, int heads, double qkScale, int ffnMult, bool cross, bool rope)
    {
        _constructionEngine = engine;
        _width = width;
        _hidden = width * ffnMult;
        LayerNormalizationLayer<T> Norm() { var l = new LayerNormalizationLayer<T>(width, 1e-5); layers.Add(l); return l; }
        DenseLayer<T> Dense(int outputs) { var l = new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()); layers.Add(l); return l; }
        AttentionNorm = Norm();
        Attention = new WhisperSpeechAttention<T>(engine, layers, width, heads, qkScale, rope);
        if (cross)
        {
            CrossNorm = Norm();
            CrossAttention = new WhisperSpeechAttention<T>(engine, layers, width, heads, qkScale, rope);
        }
        MlpNorm = Norm();
        Mlp1 = Dense(_hidden);
        Mlp2 = Dense(width);
    }

    public LayerNormalizationLayer<T> AttentionNorm { get; }
    public WhisperSpeechAttention<T> Attention { get; }
    public LayerNormalizationLayer<T>? CrossNorm { get; }
    public WhisperSpeechAttention<T>? CrossAttention { get; }
    public LayerNormalizationLayer<T> MlpNorm { get; }
    public DenseLayer<T> Mlp1 { get; }
    public DenseLayer<T> Mlp2 { get; }

    public Tensor<T> Forward(Tensor<T> x, int[] positions, Tensor<T>? xa, int[]? xaPositions, bool causal,
        WhisperSpeechAttention<T>.Cache? selfCache = null, WhisperSpeechAttention<T>.Cache? crossCache = null)
    {
        var normed = AttentionNorm.Forward(x);
        x = _engine.TensorAdd(x, Attention.Forward(normed, positions, normed, positions, causal, selfCache));
        if (CrossAttention is not null)
        {
            var crossNormed = CrossNorm!.Forward(x);
            bool cached = crossCache?.Keys is not null;
            x = _engine.TensorAdd(x, CrossAttention.Forward(crossNormed, positions, cached ? null : xa, xaPositions ?? Array.Empty<int>(), false,
                crossCache, appendToCache: false));
        }
        var h = Mlp2.Forward(ActivationHelper.ExactGelu(Mlp1.Forward(MlpNorm.Forward(x)), _engine));
        return _engine.TensorAdd(x, h);
    }

    public void LoadTorchWeights(Func<string, double[]?> read, string prefix) => LoadTorchWeights(TorchTensorSource.From(read), prefix);

    /// <summary>Loads the same tensors from <paramref name="source"/>, each copied straight into its layer.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        TorchParameters.LayerNorm(_engine, AttentionNorm, source, prefix + "attn_ln.weight", prefix + "attn_ln.bias");
        Attention.LoadTorchWeights(source, prefix + "attn.");
        if (CrossAttention is not null)
        {
            TorchParameters.LayerNorm(_engine, CrossNorm!, source, prefix + "cross_attn_ln.weight", prefix + "cross_attn_ln.bias");
            CrossAttention.LoadTorchWeights(source, prefix + "cross_attn.");
        }
        TorchParameters.LayerNorm(_engine, MlpNorm, source, prefix + "mlp_ln.weight", prefix + "mlp_ln.bias");
        TorchParameters.Linear(_engine, Mlp1, _width, _hidden, source, prefix + "mlp.0.weight", prefix + "mlp.0.bias");
        TorchParameters.Linear(_engine, Mlp2, _hidden, _width, source, prefix + "mlp.2.weight", prefix + "mlp.2.bias");
    }
}

/// <summary>
/// WhisperSpeech's <c>FlexEmbeddings</c>: a table of <c>codes</c> rows in the frozen width (the semantic or acoustic
/// codebook's), projected to the model width (<c>emb_to_hidden</c>) when they differ; ids at or above <c>codes</c> read a
/// separate table of special rows in the model width. Unembedding projects back (<c>hidden_to_emb</c>) and scores against
/// the main rows, then appends the special rows' scores.
/// </summary>
internal sealed class WhisperSpeechEmbeddings<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    public WhisperSpeechEmbeddings(IEngine engine, List<LayerBase<T>> layers, int codes, int width, int specialCodes, int frozenWidth, bool unembed,
        WhisperSpeechEmbeddings<T>? sharedSpecial = null)
    {
        _constructionEngine = engine;
        Codes = codes;
        Width = width;
        FrozenWidth = frozenWidth;
        SpecialCodes = specialCodes;
        Main = new BiasFreeLinearLayer<T>(1, codes * frozenWidth);
        layers.Add(Main);
        if (frozenWidth != width)
        {
            EmbedToHidden = new DenseLayer<T>(width, (IActivationFunction<T>)new IdentityActivation<T>());
            layers.Add(EmbedToHidden);
            if (unembed)
            {
                HiddenToEmbed = new DenseLayer<T>(frozenWidth, (IActivationFunction<T>)new IdentityActivation<T>());
                layers.Add(HiddenToEmbed);
            }
        }
        if (specialCodes > 0)
        {
            Special = sharedSpecial?.Special ?? new BiasFreeLinearLayer<T>(1, specialCodes * width);
            if (sharedSpecial?.Special is null) layers.Add(Special);
        }
    }

    public int Codes { get; }
    public int Width { get; }
    public int FrozenWidth { get; }
    public int SpecialCodes { get; }
    public BiasFreeLinearLayer<T> Main { get; }
    public DenseLayer<T>? EmbedToHidden { get; }
    public DenseLayer<T>? HiddenToEmbed { get; }
    public BiasFreeLinearLayer<T>? Special { get; }

    private Tensor<T> Rows(BiasFreeLinearLayer<T> table, int rows, int dim, IReadOnlyList<int> ids)
    {
        var index = new Tensor<int>(new[] { ids.Count }, new Vector<int>(ids.ToArray()));
        return _engine.TensorIndexSelect(_engine.Reshape(table.Weights, new[] { rows, dim }), index, 0);
    }

    /// <summary>Embeddings <c>[n, width]</c> of ids.</summary>
    public Tensor<T> Embed(IReadOnlyList<int> ids)
    {
        var main = Rows(Main, Codes, FrozenWidth, ids.Select(id => id >= Codes ? 0 : id).ToArray());
        if (EmbedToHidden is not null) main = EmbedToHidden.Forward(main);
        if (Special is null || ids.All(id => id < Codes)) return main;
        var special = Rows(Special, SpecialCodes, Width, ids.Select(id => id >= Codes ? id - Codes : 0).ToArray());
        var specialFlags = new T[ids.Count];
        var mainFlags = new T[ids.Count];
        T one = NumOps.One, zero = NumOps.Zero;
        for (int i = 0; i < ids.Count; i++)
        {
            specialFlags[i] = ids[i] >= Codes ? one : zero;
            mainFlags[i] = ids[i] >= Codes ? zero : one;
        }
        var isSpecial = new Tensor<T>(specialFlags, new[] { ids.Count, 1 });
        var isMain = new Tensor<T>(mainFlags, new[] { ids.Count, 1 });
        var shape = new[] { ids.Count, Width };
        return _engine.TensorAdd(_engine.TensorMultiply(main, _engine.TensorBroadcastTo(isMain, shape)),
            _engine.TensorMultiply(special, _engine.TensorBroadcastTo(isSpecial, shape)));
    }

    /// <summary>Logits <c>[n, codes + special]</c> of hidden states <c>[n, width]</c>.</summary>
    public Tensor<T> Unembed(Tensor<T> x)
    {
        var projected = HiddenToEmbed is not null ? HiddenToEmbed.Forward(x) : x;
        var main = _engine.TensorMatMul(projected, _engine.TensorTranspose(_engine.Reshape(Main.Weights, new[] { Codes, FrozenWidth })));
        if (Special is null) return main;
        var special = _engine.TensorMatMul(x, _engine.TensorTranspose(_engine.Reshape(Special.Weights, new[] { SpecialCodes, Width })));
        return _engine.TensorConcatenate(new[] { main, special }, 1);
    }

    public void LoadTorchWeights(Func<string, double[]?> read, string prefix, bool loadSpecial = true) => LoadTorchWeights(TorchTensorSource.From(read), prefix, loadSpecial);

    /// <summary>Loads the same tensors from <paramref name="source"/>, each copied straight into its layer.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix, bool loadSpecial = true)
    {
        TorchParameters.Linear(Main, 1, Codes * FrozenWidth, source, prefix + "main.weight");
        if (EmbedToHidden is not null) TorchParameters.Linear(_engine, EmbedToHidden, FrozenWidth, Width, source, prefix + "emb_to_hidden.weight", prefix + "emb_to_hidden.bias");
        if (HiddenToEmbed is not null) TorchParameters.Linear(_engine, HiddenToEmbed, Width, FrozenWidth, source, prefix + "hidden_to_emb.weight", prefix + "hidden_to_emb.bias");
        if (Special is not null && loadSpecial) TorchParameters.Linear(Special, 1, SpecialCodes * Width, source, prefix + "special.weight");
    }
}
