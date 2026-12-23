using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using Newtonsoft.Json.Linq;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Reads a Hugging Face decoder checkpoint into a <see cref="LlamaNetwork{T}"/>: its <c>config.json</c> (or the
/// <c>llm_config</c> of a multimodal model) as a <see cref="LlamaConfiguration"/>, and its weights under the names the
/// network loads. Knows <c>llama</c>, <c>qwen2</c>, <c>qwen3</c>, <c>internlm2</c> and <c>phi3</c>.
/// </summary>
internal sealed class LlamaCheckpoint
{
    private const string Llama = "llama", Qwen2 = "qwen2", Qwen3 = "qwen3", InternLm2 = "internlm2", Phi3 = "phi3";

    /// <summary>Reads the decoder's configuration.</summary>
    /// <param name="config">The decoder's <c>config.json</c>.</param>
    /// <exception cref="NotSupportedException">The decoder, or one of its settings, is not one the network computes.</exception>
    public LlamaCheckpoint(JObject config)
    {
        if (config is null) throw new ArgumentNullException(nameof(config));
        var read = HuggingFaceConfig.Parse(config.ToString());
        ModelType = read.ModelType.ToLowerInvariant();
        if (ModelType is not (Llama or Qwen2 or Qwen3 or InternLm2 or Phi3))
            throw new NotSupportedException($"The decoder '{read.ModelType}' is not supported (supported: {Llama}, {Qwen2}, {Qwen3}, {InternLm2}, {Phi3}).");
        if (!string.Equals(read.HiddenActivation, "silu", StringComparison.OrdinalIgnoreCase))
            throw new NotSupportedException($"The {ModelType} decoder needs the activation 'silu', not '{read.HiddenActivation}'.");
        // Qwen2's attention always has its biases; the others name them, on the output projection too, and no release sets them.
        string biasKey = ModelType == InternLm2 ? "bias" : "attention_bias";
        if (ModelType != Qwen2 && ((bool?)config[biasKey] ?? false))
            throw new NotSupportedException($"A {ModelType} decoder with '{biasKey}' set is not supported.");
        // Phi-3 always attends within its window; Qwen only when told to. A window as long as the context changes nothing.
        bool windowed = ModelType == Phi3 || ((bool?)config["use_sliding_window"] ?? false);
        if (windowed && (int?)config["sliding_window"] is int window && window < read.MaxPositionEmbeddings)
            throw new NotSupportedException($"Attention within a window of {window} positions, shorter than the context of {read.MaxPositionEmbeddings}, is not supported.");
        Configuration = new LlamaConfiguration
        {
            VocabSize = read.VocabSize,
            Hidden = read.HiddenSize,
            Layers = read.NumHiddenLayers,
            Heads = read.NumAttentionHeads,
            KeyValueHeads = read.NumKeyValueHeads,
            HeadDim = read.HeadDim,
            Intermediate = read.IntermediateSize,
            RmsEpsilon = read.RmsNormEps,
            RopeTheta = read.RopeTheta,
            RotaryScaling = read.RopeScaling,
            PartialRotaryFactor = (double?)config["partial_rotary_factor"] ?? 1,
            AttentionBias = ModelType == Qwen2,
            QueryKeyNorm = ModelType == Qwen3,
            TieWordEmbeddings = read.TieWordEmbeddings,
            // InternLM2's attention has no dropout.
            AttentionDropout = ModelType == InternLm2 ? 0 : (double?)config["attention_dropout"] ?? 0,
        };
    }

    /// <summary>The checkpoint's <c>model_type</c>.</summary>
    public string ModelType { get; }

    /// <summary>The decoder's shape.</summary>
    public LlamaConfiguration Configuration { get; }

    /// <summary>The checkpoint's tensors under the names <see cref="LlamaNetwork{T}.LoadTorchWeights(TorchTensorSource, string, string)"/>
    /// asks for, with InternLM2's and Phi-3's joint matrices taken apart.</summary>
    /// <param name="stored">The decoder's tensors, any outer prefix such as <c>language_model.</c> already removed.</param>
    public TorchTensorSource Weights(TorchTensorSource stored)
    {
        if (stored is null) throw new ArgumentNullException(nameof(stored));
        return ModelType switch
        {
            InternLm2 => stored.WithJointRows(InternLm2Joint).WithNames(InternLm2Name),
            Phi3 => stored.WithJointRows(Phi3Joint),
            _ => stored,
        };
    }

    // InternLM2's own names. Its three attention inputs keep Llama's until InternLm2Joint finds them in wqkv.
    private static readonly (string Llama, string InternLm2)[] Names =
    {
        ("embed_tokens.weight", "tok_embeddings.weight"),
        ("lm_head.weight", "output.weight"),
        (".input_layernorm.weight", ".attention_norm.weight"),
        (".post_attention_layernorm.weight", ".ffn_norm.weight"),
        (".self_attn.o_proj.weight", ".attention.wo.weight"),
        (".mlp.gate_proj.weight", ".feed_forward.w1.weight"),
        (".mlp.down_proj.weight", ".feed_forward.w2.weight"),
        (".mlp.up_proj.weight", ".feed_forward.w3.weight"),
    };

    private static string InternLm2Name(string name)
    {
        foreach (var (llama, own) in Names)
            if (Stem(name, llama) is { } stem) return stem + own;
        return name;
    }

    // wqkv holds, for each key-value head in turn, the rows of the query heads it serves, then its key's, then its value's.
    private TorchTensorSource.JointRows? InternLm2Joint(string name)
    {
        var c = Configuration;
        int head = c.ResolvedHeadDim, groups = c.Heads / c.KeyValueHeads, group = (groups + 2) * head;
        TorchTensorSource.JointRows Rows(string stem, int start, int count) => new(
            stem + ".attention.wqkv.weight", c.KeyValueHeads * group, c.Hidden, c.KeyValueHeads * count, row =>
            {
                int within = row % group - start;
                return within < 0 || within >= count ? -1 : row / group * count + within;
            });
        if (Stem(name, ".self_attn.q_proj.weight") is { } query) return Rows(query, 0, groups * head);
        if (Stem(name, ".self_attn.k_proj.weight") is { } key) return Rows(key, groups * head, head);
        return Stem(name, ".self_attn.v_proj.weight") is { } value ? Rows(value, (groups + 1) * head, head) : null;
    }

    // qkv_proj stacks the query, key and value projections; gate_up_proj the gate and the up projection.
    private TorchTensorSource.JointRows? Phi3Joint(string name)
    {
        var c = Configuration;
        int query = c.Heads * c.ResolvedHeadDim, key = c.KeyValueHeads * c.ResolvedHeadDim;
        TorchTensorSource.JointRows Rows(string joint, int stored, int start, int count) => new(
            joint, stored, c.Hidden, count, row => row < start || row >= start + count ? -1 : row - start);
        if (Stem(name, ".q_proj.weight") is { } q) return Rows(q + ".qkv_proj.weight", query + 2 * key, 0, query);
        if (Stem(name, ".k_proj.weight") is { } k) return Rows(k + ".qkv_proj.weight", query + 2 * key, query, key);
        if (Stem(name, ".v_proj.weight") is { } v) return Rows(v + ".qkv_proj.weight", query + 2 * key, query + key, key);
        if (Stem(name, ".gate_proj.weight") is { } gate) return Rows(gate + ".gate_up_proj.weight", 2 * c.Intermediate, 0, c.Intermediate);
        return Stem(name, ".up_proj.weight") is { } up ? Rows(up + ".gate_up_proj.weight", 2 * c.Intermediate, c.Intermediate, c.Intermediate) : null;
    }

    private static string? Stem(string name, string ending) =>
        name.EndsWith(ending, StringComparison.Ordinal) ? name.Substring(0, name.Length - ending.Length) : null;
}
