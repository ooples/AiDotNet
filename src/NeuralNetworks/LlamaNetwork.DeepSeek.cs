using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// DeepSeek's multi-head latent attention (DeepSeek-AI 2024, arXiv 2405.04434): keys and values come from one narrow vector
/// per token, and only a part of each query and key, which the heads share for the key, turns with the position.
/// </summary>
internal sealed record LlamaLatentAttention
{
    /// <summary>The width of the vector the keys and values come from (<c>kv_lora_rank</c>).</summary>
    public int KeyValueRank { get; init; } = 512;

    /// <summary>The width of a query or key head's part without position (<c>qk_nope_head_dim</c>).</summary>
    public int PositionFreeHeadDim { get; init; } = 128;

    /// <summary>The width of a query or key head's part with rotary positions (<c>qk_rope_head_dim</c>).</summary>
    public int RotaryHeadDim { get; init; } = 64;

    /// <summary>The width of a value head (<c>v_head_dim</c>).</summary>
    public int ValueHeadDim { get; init; } = 128;
}

/// <summary>
/// DeepSeek-V3's mixture of experts in place of the feed-forward block (DeepSeek-AI 2024, arXiv 2412.19437): each token goes
/// through the experts with the highest sigmoid scores plus a balancing bias, weighted by the scores without it over their sum.
/// </summary>
internal sealed record LlamaExperts
{
    /// <summary>The experts a token chooses from (<c>n_routed_experts</c>).</summary>
    public int Routed { get; init; } = 64;

    /// <summary>The experts every token goes through, computed as one wide block (<c>n_shared_experts</c>).</summary>
    public int Shared { get; init; } = 2;

    /// <summary>The feed-forward width of one expert (<c>moe_intermediate_size</c>).</summary>
    public int Width { get; init; } = 1408;

    /// <summary>The experts of each token (<c>num_experts_per_tok</c>).</summary>
    public int PerToken { get; init; } = 6;

    /// <summary>The scale of the chosen experts' output (<c>routed_scaling_factor</c>).</summary>
    public double Scale { get; init; } = 2.446;

    /// <summary>The first layers, which keep a plain feed-forward block (<c>first_k_dense_replace</c>).</summary>
    public int DenseLayers { get; init; } = 1;
}

internal sealed partial class LlamaNetwork<T>
{
    // DeepseekV3RMSNorm's own epsilon, which the norm inside the attention keeps whatever the configuration says.
    private const double LatentNormEpsilon = 1e-6;

    // The most intermediate values of the experts computed at once.
    private const long ExpertValuesAtOnce = 1L << 27;

    /// <summary>The routed experts of a layer: the router, the bias that balances the choice, and one bank per projection,
    /// <c>[experts, inputs, outputs]</c> in order.</summary>
    internal sealed record ExpertBank(BiasFreeLinearLayer<T> Router, BiasFreeLinearLayer<T> Correction, BiasFreeLinearLayer<T> Gates,
        BiasFreeLinearLayer<T> Ups, BiasFreeLinearLayer<T> Downs);

    private static void ValidateDeepSeek(LlamaConfiguration c)
    {
        if (c.LatentAttention is not { } a)
        {
            if (c.Experts is not null) throw new ArgumentException("Routed experts need latent attention.", nameof(c));
            return;
        }
        if (a.KeyValueRank <= 0 || a.PositionFreeHeadDim <= 0 || a.ValueHeadDim <= 0 || a.RotaryHeadDim <= 0 || a.RotaryHeadDim % 2 != 0)
            throw new ArgumentException("Latent attention needs positive widths, and an even rotary one.", nameof(c));
        if (c.LoraRank > 0 || c.AttentionBias || c.QueryKeyNorm || c.LayerNorm || c.ProjectionBias || c.ReluFeedForward || c.SqrtAlibi
            || c.LearnedPositions > 0 || c.ResidualDropout > 0 || c.RotarySections is not null || c.KeyValueHeads != c.Heads
            || c.PartialRotaryFactor != 1 || c.HeadDim != 0 || c.ResidualMultiplier != 1 || c.AttentionMultiplier != 0)
            throw new ArgumentException("Latent attention comes with DeepSeek-V3's own blocks; the settings of other decoders do not combine with it.", nameof(c));
        if (c.Experts is { } e && (e.Routed <= 0 || e.Shared <= 0 || e.Width <= 0 || e.DenseLayers < 0 || !(e.Scale > 0)
            || e.PerToken <= 0 || e.PerToken > Math.Min(16, e.Routed)))
            throw new ArgumentException("Experts need positive counts, and a token at most 16 of them.", nameof(c));
    }

    // The layers of one DeepSeek-V3 block. Query, Key and Value are q_proj, kv_a_proj_with_mqa and kv_b_proj; Gate, Up and Down
    // are the plain feed-forward block or the shared experts.
    private static Layer DeepSeekLayer(LlamaConfiguration c, LlamaLatentAttention a, int index, Func<int, int, BiasFreeLinearLayer<T>> linear)
    {
        int h = c.Hidden, keyHead = a.PositionFreeHeadDim + a.RotaryHeadDim;
        var experts = index >= (c.Experts?.DenseLayers ?? 0) ? c.Experts : null;
        int width = experts is null ? c.Intermediate : experts.Shared * experts.Width;
        var input = linear(1, h);
        var query = linear(h, c.Heads * keyHead);
        var key = linear(h, a.KeyValueRank + a.RotaryHeadDim);
        var norm = linear(1, a.KeyValueRank);
        var value = linear(a.KeyValueRank, c.Heads * (a.PositionFreeHeadDim + a.ValueHeadDim));
        var output = linear(c.Heads * a.ValueHeadDim, h);
        var post = linear(1, h);
        ExpertBank? bank = null;
        if (experts is not null)
        {
            int values = checked(experts.Routed * h * experts.Width);
            bank = new ExpertBank(linear(h, experts.Routed), linear(1, experts.Routed), linear(1, values), linear(1, values), linear(1, values));
        }
        return new Layer(input, query, key, value, output, post, linear(h, width), linear(h, width), linear(width, h), null, null)
        {
            LatentNorm = norm, Experts = bank,
        };
    }

    /// <summary>The layers whose weights are not learned from the loss: the routers' balancing biases.</summary>
    public IEnumerable<LayerBase<T>> UntrainedLayers => Layers.Select(layer => layer.Experts?.Correction).OfType<LayerBase<T>>();

    /// <summary>The matrices a parameter holds one after the other, <c>(count, rows, columns)</c>, when it is a bank of experts;
    /// null otherwise. An optimizer that works on whole matrices steps each expert's on its own.</summary>
    public (int Count, int Rows, int Columns)? StackedMatrices(Tensor<T> parameter)
    {
        if (Configuration.Experts is not { } e) return null;
        foreach (var layer in Layers)
        {
            if (layer.Experts is not { } bank) continue;
            if (ReferenceEquals(parameter, bank.Gates.Weights) || ReferenceEquals(parameter, bank.Ups.Weights)) return (e.Routed, Configuration.Hidden, e.Width);
            if (ReferenceEquals(parameter, bank.Downs.Weights)) return (e.Routed, e.Width, Configuration.Hidden);
        }
        return null;
    }

    private Tensor<T> RunDeepSeek(Layer layer, LlamaLatentAttention a, Tensor<T> x, Tensor<T> cos, Tensor<T> sin, Tensor<T> bias, LlamaCache<T>? cache, int index)
    {
        x = _engine.TensorAdd(x, LatentAttention(layer, a, RmsNorm(layer.InputNorm, x), cos, sin, bias, cache, index));
        var post = RmsNorm(layer.PostNorm, x);
        var block = Rows(layer.Down, _engine.TensorMultiply(_engine.Swish(Rows(layer.Gate, post)), Rows(layer.Up, post)));
        if (layer.Experts is { } bank && Configuration.Experts is { } experts) block = _engine.TensorAdd(block, Routed(bank, experts, post));
        return _engine.TensorAdd(x, block);
    }

    private Tensor<T> LatentAttention(Layer layer, LlamaLatentAttention a, Tensor<T> x, Tensor<T> cos, Tensor<T> sin, Tensor<T> bias, LlamaCache<T>? cache, int index)
    {
        int b = x.Shape[0], l = x.Shape[1], heads = Configuration.Heads, free = a.PositionFreeHeadDim, turned = a.RotaryHeadDim, keyHead = free + turned;
        Tensor<T> Heads(Tensor<T> t, int count) => _engine.TensorPermute(_engine.Reshape(t, new[] { b, l, count, t.Shape[2] / count }), new[] { 0, 2, 1, 3 });
        // The angles turn neighbouring dimensions: the even ones come first, the odd ones after them, and then as in LLaMA.
        Tensor<T> Turn(Tensor<T> t)
        {
            int count = t.Shape[1];
            var pairs = _engine.TensorPermute(_engine.Reshape(t, new[] { b, count, l, turned / 2, 2 }), new[] { 0, 1, 2, 4, 3 });
            return Rotate(_engine.Reshape(pairs, new[] { b, count, l, turned }), cos, sin);
        }
        var q = Heads(Rows(layer.Query, x), heads);
        q = _engine.TensorConcatenate(new[] { _engine.TensorNarrow(q, 3, 0, free), Turn(_engine.TensorNarrow(q, 3, free, turned)) }, 3);
        var latent = Rows(layer.Key, x);
        var norm = layer.LatentNorm ?? throw new InvalidOperationException("A latent attention layer has its norm.");
        var both = Heads(Rows(layer.Value, RmsNorm(norm, _engine.TensorNarrow(latent, 2, 0, a.KeyValueRank), LatentNormEpsilon)), heads);
        var turnedKey = Turn(Heads(_engine.TensorNarrow(latent, 2, a.KeyValueRank, turned), 1));
        var k = _engine.TensorConcatenate(new[] { _engine.TensorNarrow(both, 3, 0, free), _engine.TensorBroadcastTo(turnedKey, new[] { b, heads, l, turned }) }, 3);
        var v = _engine.TensorNarrow(both, 3, free, a.ValueHeadDim);
        if (cache is not null)
        {
            if (cache.Layers[index] is { } held)
            {
                k = _engine.TensorConcatenate(new[] { held.Keys, k }, 2);
                v = _engine.TensorConcatenate(new[] { held.Values, v }, 2);
            }
            cache.Layers[index] = (k, v);
        }
        int keys = k.Shape[2];
        var scores = _engine.TensorMultiplyScalar(_engine.BatchMatMul(_engine.Reshape(q, new[] { b * heads, l, keyHead }),
            _engine.TensorPermute(_engine.Reshape(k, new[] { b * heads, keys, keyHead }), new[] { 0, 2, 1 })), NumOps.FromDouble(1.0 / Math.Sqrt(keyHead)));
        scores = _engine.TensorAdd(_engine.Reshape(scores, new[] { b, heads, l, keys }), _engine.TensorBroadcastTo(bias, new[] { b, heads, l, keys }));
        var probabilities = _engine.Reshape(_engine.Softmax(scores, axis: 3), new[] { b * heads, l, keys });
        if (layer.AttentionDropout is { } dropout) probabilities = dropout.Forward(probabilities);
        var context = _engine.Reshape(_engine.BatchMatMul(probabilities, _engine.Reshape(v, new[] { b * heads, keys, a.ValueHeadDim })), new[] { b, heads, l, a.ValueHeadDim });
        return Rows(layer.Output, _engine.Reshape(_engine.TensorPermute(context, new[] { 0, 2, 1, 3 }), new[] { b, l, heads * a.ValueHeadDim }));
    }

    // The chosen experts' output [B, L, Hidden].
    private Tensor<T> Routed(ExpertBank bank, LlamaExperts e, Tensor<T> x)
    {
        int h = Configuration.Hidden, rows = x.Length / h;
        var flat = _engine.Reshape(x, new[] { rows, h });
        var scores = _engine.Sigmoid(bank.Router.Forward(flat));
        var correction = _engine.Reshape(Value(bank.Correction), new[] { e.Routed });
        var gates = _engine.Reshape(Value(bank.Gates), new[] { e.Routed, h, e.Width });
        var ups = _engine.Reshape(Value(bank.Ups), new[] { e.Routed, h, e.Width });
        var downs = _engine.Reshape(Value(bank.Downs), new[] { e.Routed, e.Width, h });
        int step = (int)Math.Max(1, Math.Min(rows, ExpertValuesAtOnce / ((long)e.PerToken * Math.Max(2L * e.Width, h))));
        var parts = new List<Tensor<T>>();
        for (int at = 0; at < rows; at += step)
        {
            int count = Math.Min(step, rows - at);
            Tensor<T> Part(Tensor<T> all) => count == rows ? all : _engine.TensorNarrow(all, 0, at, count);
            parts.Add(AiDotNet.Tensors.Engines.MixtureOfExperts.SwiGluExperts(_engine, Part(flat), Part(scores), correction, gates, ups, downs, e.PerToken, 1, out _));
        }
        var y = parts.Count == 1 ? parts[0] : _engine.TensorConcatenate(parts.ToArray(), 0);
        return _engine.Reshape(_engine.TensorMultiplyScalar(y, NumOps.FromDouble(e.Scale)), x.Shape.ToArray());
    }

    // One DeepSeek-V3 layer of a state dict, its names after `name`.
    private void LoadDeepSeekLayer(Layer layer, LlamaLatentAttention a, TorchTensorSource source, string name)
    {
        var c = Configuration;
        int h = c.Hidden;
        void Linear(BiasFreeLinearLayer<T> target, string tensor, int inputs, int outputs) => TorchParameters.Linear(target, inputs, outputs, source, name + tensor);
        void Vector(BiasFreeLinearLayer<T> target, string tensor, int length) => TorchParameters.Linear(target, 1, length, source, name + tensor, new[] { length });
        Vector(layer.InputNorm, ".input_layernorm.weight", h);
        Linear(layer.Query, ".self_attn.q_proj.weight", h, c.Heads * (a.PositionFreeHeadDim + a.RotaryHeadDim));
        Linear(layer.Key, ".self_attn.kv_a_proj_with_mqa.weight", h, a.KeyValueRank + a.RotaryHeadDim);
        Vector(layer.LatentNorm ?? throw new InvalidOperationException("A latent attention layer has its norm."), ".self_attn.kv_a_layernorm.weight", a.KeyValueRank);
        Linear(layer.Value, ".self_attn.kv_b_proj.weight", a.KeyValueRank, c.Heads * (a.PositionFreeHeadDim + a.ValueHeadDim));
        Linear(layer.Output, ".self_attn.o_proj.weight", c.Heads * a.ValueHeadDim, h);
        Vector(layer.PostNorm, ".post_attention_layernorm.weight", h);
        var experts = layer.Experts is null ? null : c.Experts;
        string block = experts is null ? ".mlp." : ".mlp.shared_experts.";
        int width = experts is null ? c.Intermediate : experts.Shared * experts.Width;
        Linear(layer.Gate, block + "gate_proj.weight", h, width);
        Linear(layer.Up, block + "up_proj.weight", h, width);
        Linear(layer.Down, block + "down_proj.weight", width, h);
        if (layer.Experts is not { } bank || experts is null) return;
        Linear(bank.Router, ".mlp.gate.weight", h, experts.Routed);
        Vector(bank.Correction, ".mlp.gate.e_score_correction_bias", experts.Routed);
        void Bank(BiasFreeLinearLayer<T> target, string projection, int inputs, int outputs)
        {
            var values = TorchParameters.WeightsToWrite(target, 1, experts.Routed * inputs * outputs);
            for (int e = 0; e < experts.Routed; e++)
                source.CopyTransposedInto($"{name}.mlp.experts.{e}.{projection}.weight", outputs, inputs, values, e * inputs * outputs);
            TorchParameters.Commit(target, values);
        }
        Bank(bank.Gates, "gate_proj", h, experts.Width);
        Bank(bank.Ups, "up_proj", h, experts.Width);
        Bank(bank.Downs, "down_proj", experts.Width, h);
    }
}
