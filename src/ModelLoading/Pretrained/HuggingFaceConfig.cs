using AiDotNet.NeuralNetworks.Layers;
using Newtonsoft.Json.Linq;

namespace AiDotNet.ModelLoading.Pretrained;

/// <summary>
/// A strongly-typed view over a Hugging Face decoder <c>config.json</c> (the LLaMA / Mistral /
/// Qwen2 text-model family). Only the fields needed to reconstruct the architecture are read;
/// unknown fields are ignored so newer configs still parse.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Every Hugging Face model ships a small <c>config.json</c> that
/// describes its shape — how wide it is, how many layers, how many attention heads, and so on.
/// This class turns that JSON into typed properties AiDotNet can build a matching model from.
/// </para>
/// </remarks>
public sealed class HuggingFaceConfig
{
    /// <summary>The declared architecture classes, e.g. <c>["LlamaForCausalLM"]</c>. May be empty.</summary>
    public IReadOnlyList<string> Architectures { get; private init; } = Array.Empty<string>();

    /// <summary>The short model type, e.g. <c>"llama"</c>, <c>"mistral"</c>, <c>"qwen2"</c>.</summary>
    public string ModelType { get; private init; } = string.Empty;

    /// <summary>Model (residual stream) width — the embedding / hidden dimension.</summary>
    public int HiddenSize { get; private init; }

    /// <summary>Feed-forward inner dimension (the SwiGLU gate/up width).</summary>
    public int IntermediateSize { get; private init; }

    /// <summary>Number of stacked decoder blocks.</summary>
    public int NumHiddenLayers { get; private init; }

    /// <summary>Number of query attention heads.</summary>
    public int NumAttentionHeads { get; private init; }

    /// <summary>
    /// Number of key/value heads. Equals <see cref="NumAttentionHeads"/> for multi-head attention;
    /// smaller for grouped-query attention (GQA). Defaults to <see cref="NumAttentionHeads"/> when
    /// the config omits it.
    /// </summary>
    public int NumKeyValueHeads { get; private init; }

    /// <summary>Vocabulary size (embedding rows and LM-head columns).</summary>
    public int VocabSize { get; private init; }

    /// <summary>Per-head dimension. Uses the config's <c>head_dim</c> when present, else
    /// <see cref="HiddenSize"/> / <see cref="NumAttentionHeads"/>.</summary>
    public int HeadDim { get; private init; }

    /// <summary>RMSNorm epsilon.</summary>
    public double RmsNormEps { get; private init; }

    /// <summary>RoPE base frequency (<c>rope_theta</c>).</summary>
    public double RopeTheta { get; private init; }

    /// <summary>Maximum position (context length) the RoPE table was trained for.</summary>
    public int MaxPositionEmbeddings { get; private init; }

    /// <summary>Whether the LM head shares weights with the input embedding.</summary>
    public bool TieWordEmbeddings { get; private init; }

    /// <summary>Feed-forward activation name, e.g. <c>"silu"</c>.</summary>
    public string HiddenActivation { get; private init; } = "silu";

    /// <summary>On-disk weight precision, e.g. <c>"bfloat16"</c>. Empty when unspecified.</summary>
    public string TorchDtype { get; private init; } = string.Empty;

    /// <summary>Final-logit soft-cap magnitude (Gemma-2 <c>final_logit_softcapping</c>); null when absent.</summary>
    public double? FinalLogitSoftcapping { get; private init; }

    /// <summary>Attention-logit soft-cap magnitude (Gemma-2 <c>attn_logit_softcapping</c>); null when absent.</summary>
    public double? AttnLogitSoftcapping { get; private init; }

    /// <summary>Gemma-2 <c>query_pre_attn_scalar</c>: attention scores scale by its inverse square root; null = head dimension.</summary>
    public double? QueryPreAttnScalar { get; private init; }

    /// <summary>Logit multiplier (Cohere <c>logit_scale</c>); null when absent.</summary>
    public double? LogitScale { get; private init; }

    /// <summary>Number of MoE experts (<c>num_local_experts</c> or <c>num_experts</c>); 0 for a dense decoder.</summary>
    public int NumLocalExperts { get; private init; }

    /// <summary>Experts activated per token (<c>num_experts_per_tok</c>); 0 for a dense decoder.</summary>
    public int NumExpertsPerTok { get; private init; }

    /// <summary>Routed-expert inner dimension (<c>moe_intermediate_size</c>); 0 when not an MoE decoder that
    /// distinguishes it from <see cref="IntermediateSize"/>.</summary>
    public int MoeIntermediateSize { get; private init; }

    /// <summary>Shared-expert inner dimension (Qwen2-MoE <c>shared_expert_intermediate_size</c>); 0 when absent.</summary>
    public int SharedExpertIntermediateSize { get; private init; }

    /// <summary>Beginning-of-sequence token id, when declared.</summary>
    public int? BosTokenId { get; private init; }

    /// <summary>End-of-sequence token id, when declared (the first of them when the config lists several).</summary>
    public int? EosTokenId { get; private init; }

    /// <summary>
    /// Every end-of-sequence token id the config declares: <c>eos_token_id</c> may be a single id or a list (Llama 3.x,
    /// Gemma-2), and generation stops on any of them. Empty when none is declared.
    /// </summary>
    public IReadOnlyList<int> EosTokenIds { get; private init; } = Array.Empty<int>();

    /// <summary>
    /// The config's <c>rope_scaling</c> (or transformers-5 <c>rope_parameters</c>) rule — linear, dynamic, yarn, llama3
    /// or longrope — or null for plain RoPE. Every decoder builder applies it to its rotary attention.
    /// </summary>
    internal RotaryScaling? RopeScaling { get; private init; }

    /// <summary>Whether an MoE router renormalizes its kept top-k probabilities (<c>norm_topk_prob</c>); null when
    /// absent (the architecture's own default applies: Mixtral always renormalizes, OLMoE and Qwen2-MoE do not).</summary>
    public bool? NormTopKProb { get; private init; }

    /// <summary>
    /// The number of outputs asked for with <see cref="PretrainedSource.WithOutputClasses"/>, or null to build the
    /// checkpoint's own. An architecture's factory builds its last layer with this many outputs and leaves it untrained
    /// when the checkpoint has another number.
    /// </summary>
    public int? OutputClasses { get; private set; }

    /// <summary>The declared <c>layer_norm_eps</c>, or null: each architecture has a default of its own.</summary>
    internal double? LayerNormEpsilon { get; private init; }

    /// <summary>The names of the classes the checkpoint was trained on, in order; empty when it declares none.</summary>
    internal IReadOnlyList<string> LabelNames { get; private init; } = Array.Empty<string>();

    /// <summary>Vision checkpoint image size (<c>image_size</c>), when declared.</summary>
    internal int ImageSize { get; private init; }

    /// <summary>Vision checkpoint input channel count (<c>num_channels</c>), when declared.</summary>
    internal int NumChannels { get; private init; }

    /// <summary>Classification label count (<c>num_labels</c> or <c>id2label</c> length), when declared.</summary>
    internal int NumLabels { get; private init; }

    /// <summary>Width multiplier (<c>depth_multiplier</c> / <c>width_multiplier</c>) for MobileNet checkpoints.</summary>
    internal double DepthMultiplier { get; private init; } = 1.0;

    /// <summary>Parses a <c>config.json</c> from its JSON text.</summary>
    /// <param name="json">The raw JSON contents.</param>
    /// <exception cref="ArgumentException">Thrown when <paramref name="json"/> is null/empty.</exception>
    /// <exception cref="InvalidDataException">Thrown when the JSON is malformed or a required
    /// dimension is missing or non-positive.</exception>
    public static HuggingFaceConfig Parse(string json)
    {
        if (string.IsNullOrWhiteSpace(json))
            throw new ArgumentException("config.json content must be non-empty.", nameof(json));

        JObject root;
        try
        {
            root = JObject.Parse(json);
        }
        catch (Newtonsoft.Json.JsonException ex)
        {
            throw new InvalidDataException("config.json is not valid JSON: " + ex.Message);
        }

        var architectures = new List<string>();
        if (root["architectures"] is JArray archArray)
        {
            foreach (var token in archArray)
            {
                var name = (string?)token;
                if (name is not null && name.Trim().Length > 0)
                    architectures.Add(name);
            }
        }

        // DBRX uses a different config schema (d_model / n_heads / n_layers, with nested attn_config +
        // ffn_config); translate it to the common shape.
        string modelType = (string?)root["model_type"] ?? string.Empty;
        if (string.Equals(modelType, "dbrx", StringComparison.OrdinalIgnoreCase))
            return ParseDbrx(root, architectures);

        if (string.Equals(modelType, "mobilenet_v2", StringComparison.OrdinalIgnoreCase)
            || architectures.Any(a => a.StartsWith("MobileNetV2", StringComparison.OrdinalIgnoreCase)))
        {
            int numLabels = OptionalInt(root, "num_labels")
                ?? (root["id2label"] as JObject)?.Count
                ?? 1000;
            return new HuggingFaceConfig
            {
                Architectures = architectures,
                ModelType = string.IsNullOrWhiteSpace(modelType) ? "mobilenet_v2" : modelType,
                ImageSize = OptionalInt(root, "image_size") ?? 224,
                NumChannels = OptionalInt(root, "num_channels") ?? 3,
                NumLabels = numLabels > 0 ? numLabels : 1000,
                DepthMultiplier = OptionalDouble(root, "depth_multiplier")
                    ?? OptionalDouble(root, "width_multiplier") ?? 1.0,
                TorchDtype = (string?)root["torch_dtype"] ?? string.Empty,
            };
        }

        int hiddenSize = RequirePositive(root, "hidden_size");
        int numHeads = RequirePositive(root, "num_attention_heads");
        int numKvHeads = OptionalInt(root, "num_key_value_heads") ?? numHeads;
        int headDim = OptionalInt(root, "head_dim") ?? (hiddenSize / numHeads);

        if (numKvHeads <= 0 || numHeads % numKvHeads != 0)
            throw new InvalidDataException(
                $"num_key_value_heads ({numKvHeads}) must be a positive divisor of num_attention_heads ({numHeads}).");

        // transformers 5 moves rope_theta and the scaling rule into one rope_parameters block.
        var ropeParameters = root["rope_parameters"] as JObject;
        int maxPositions = OptionalInt(root, "max_position_embeddings") ?? 2048;
        var eosTokenIds = OptionalIntList(root, "eos_token_id");

        return new HuggingFaceConfig
        {
            Architectures = architectures,
            ModelType = (string?)root["model_type"] ?? string.Empty,
            HiddenSize = hiddenSize,
            IntermediateSize = RequirePositive(root, "intermediate_size"),
            NumHiddenLayers = RequirePositive(root, "num_hidden_layers"),
            NumAttentionHeads = numHeads,
            NumKeyValueHeads = numKvHeads,
            VocabSize = RequirePositive(root, "vocab_size"),
            HeadDim = headDim,
            RmsNormEps = OptionalDouble(root, "rms_norm_eps") ?? OptionalDouble(root, "layer_norm_eps")
                ?? OptionalDouble(root, "norm_epsilon") ?? 1e-5,
            RopeTheta = OptionalDouble(root, "rope_theta")
                ?? (ropeParameters is not null ? OptionalDouble(ropeParameters, "rope_theta") : null) ?? 10000.0,
            MaxPositionEmbeddings = maxPositions,
            RopeScaling = ParseRopeScaling(root["rope_scaling"] as JObject ?? ropeParameters, maxPositions,
                OptionalInt(root, "original_max_position_embeddings")),
            TieWordEmbeddings = (bool?)root["tie_word_embeddings"] ?? TiesWordEmbeddingsByDefault(modelType),
            HiddenActivation = (string?)root["hidden_act"] ?? (string?)root["hidden_activation"] ?? "silu",
            TorchDtype = (string?)root["torch_dtype"] ?? string.Empty,
            FinalLogitSoftcapping = OptionalDouble(root, "final_logit_softcapping"),
            AttnLogitSoftcapping = OptionalDouble(root, "attn_logit_softcapping"),
            QueryPreAttnScalar = OptionalDouble(root, "query_pre_attn_scalar"),
            LogitScale = OptionalDouble(root, "logit_scale"),
            NumLocalExperts = OptionalInt(root, "num_local_experts") ?? OptionalInt(root, "num_experts") ?? 0,
            NumExpertsPerTok = OptionalInt(root, "num_experts_per_tok") ?? 0,
            MoeIntermediateSize = OptionalInt(root, "moe_intermediate_size") ?? 0,
            SharedExpertIntermediateSize = OptionalInt(root, "shared_expert_intermediate_size") ?? 0,
            BosTokenId = FirstOrNull(OptionalIntList(root, "bos_token_id")),
            EosTokenId = FirstOrNull(eosTokenIds),
            EosTokenIds = eosTokenIds,
            NormTopKProb = (bool?)root["norm_topk_prob"],
            LayerNormEpsilon = OptionalDouble(root, "layer_norm_eps"),
            LabelNames = ReadLabelNames(root),
        };
    }

    // Transformers' per-architecture default for an omitted tie_word_embeddings: the Gemma, Cohere and StarCoder2
    // configs tie the LM head to the embedding unless told otherwise; the rest (Llama, Mistral, Qwen2, ...) do not.
    private static bool TiesWordEmbeddingsByDefault(string modelType) => modelType.ToLowerInvariant() switch
    {
        "gemma" or "gemma2" or "gemma3_text" or "cohere" or "cohere2" or "starcoder2" => true,
        _ => false,
    };

    // Translates DBRX's schema (d_model / n_heads / n_layers + nested attn_config/ffn_config) to the common shape.
    private static HuggingFaceConfig ParseDbrx(JObject root, List<string> architectures)
    {
        int hidden = RequirePositive(root, "d_model");
        int numHeads = RequirePositive(root, "n_heads");
        var attn = root["attn_config"] as JObject;
        var ffn = root["ffn_config"] as JObject;
        int numKvHeads = (attn is not null ? OptionalInt(attn, "kv_n_heads") : null) ?? numHeads;
        int headDim = hidden / numHeads;
        if (numKvHeads <= 0 || numHeads % numKvHeads != 0)
            throw new InvalidDataException(
                $"DBRX kv_n_heads ({numKvHeads}) must be a positive divisor of n_heads ({numHeads}).");

        int experts = (ffn is not null ? OptionalInt(ffn, "moe_num_experts") : null) ?? 0;
        int topK = (ffn is not null ? OptionalInt(ffn, "moe_top_k") : null) ?? 0;
        int ffnHidden = (ffn is not null ? OptionalInt(ffn, "ffn_hidden_size") : null)
            ?? throw new InvalidDataException("DBRX ffn_config.ffn_hidden_size is required.");

        return new HuggingFaceConfig
        {
            Architectures = architectures,
            ModelType = "dbrx",
            HiddenSize = hidden,
            IntermediateSize = ffnHidden,
            NumHiddenLayers = RequirePositive(root, "n_layers"),
            NumAttentionHeads = numHeads,
            NumKeyValueHeads = numKvHeads,
            VocabSize = RequirePositive(root, "vocab_size"),
            HeadDim = headDim,
            RmsNormEps = 1e-5, // DBRX uses LayerNorm; this slot carries the norm epsilon
            RopeTheta = (attn is not null ? OptionalDouble(attn, "rope_theta") : null) ?? 500000.0,
            MaxPositionEmbeddings = OptionalInt(root, "max_seq_len") ?? 2048,
            TieWordEmbeddings = (bool?)root["tie_word_embeddings"] ?? false,
            HiddenActivation = "silu",
            TorchDtype = (string?)root["torch_dtype"] ?? string.Empty,
            NumLocalExperts = experts,
            NumExpertsPerTok = topK,
            MoeIntermediateSize = ffnHidden,
            BosTokenId = FirstOrNull(OptionalIntList(root, "bos_token_id")),
            EosTokenId = FirstOrNull(OptionalIntList(root, "eos_token_id")),
            EosTokenIds = OptionalIntList(root, "eos_token_id"),
        };
    }

    /// <summary>Reads and parses a <c>config.json</c> file from disk.</summary>
    /// <param name="path">Path to the <c>config.json</c> file.</param>
    public static HuggingFaceConfig FromFile(string path)
    {
        if (string.IsNullOrWhiteSpace(path))
            throw new ArgumentException("Path must be non-empty.", nameof(path));
        if (!File.Exists(path))
            throw new FileNotFoundException($"config.json not found: {path}", path);

        return Parse(File.ReadAllText(path));
    }

    // The names in id2label by class number, or none when they are not numbered 0, 1, 2, ...
    private static IReadOnlyList<string> ReadLabelNames(JObject root)
    {
        if (root["id2label"] is not JObject id2label) return Array.Empty<string>();
        var names = new string[id2label.Count];
        for (int i = 0; i < names.Length; i++)
        {
            if ((string?)id2label[i.ToString(System.Globalization.CultureInfo.InvariantCulture)] is not { Length: > 0 } name)
                return Array.Empty<string>();
            names[i] = name;
        }

        return names;
    }

    /// <summary>
    /// Reads the file as if the checkpoint had been published with <paramref name="outputClasses"/> labels, or as it is
    /// for null.
    /// </summary>
    internal static HuggingFaceConfig FromFile(string path, int? outputClasses)
    {
        if (outputClasses is not { } count) return FromFile(path);

        var root = JObject.Parse(File.ReadAllText(path));
        root["num_labels"] = count;
        // The names belong to the labels the checkpoint was trained on, and their number would contradict the new one.
        root.Remove("id2label");
        root.Remove("label2id");
        var config = Parse(root.ToString());
        config.OutputClasses = count;
        return config;
    }

    private static int RequirePositive(JObject root, string key)
    {
        int? value = OptionalInt(root, key);
        if (value is null)
            throw new InvalidDataException($"config.json is missing required field '{key}'.");
        if (value.Value <= 0)
            throw new InvalidDataException($"config.json field '{key}' must be positive (was {value.Value}).");
        return value.Value;
    }

    private static int? OptionalInt(JObject root, string key)
    {
        var token = root[key];
        if (token is null || token.Type == JTokenType.Null)
            return null;
        return (int)token;
    }

    // A token id field that may be one id or a list of ids (eos_token_id in Llama 3.x / Gemma-2 configs); empty when
    // absent or null.
    private static int[] OptionalIntList(JObject root, string key)
    {
        var token = root[key];
        if (token is null || token.Type == JTokenType.Null)
            return Array.Empty<int>();
        if (token is JArray array)
        {
            var ids = new List<int>(array.Count);
            foreach (var item in array)
            {
                if (item.Type != JTokenType.Null && !ids.Contains((int)item))
                    ids.Add((int)item);
            }
            return ids.ToArray();
        }
        return new[] { (int)token };
    }

    private static int? FirstOrNull(int[] ids) => ids.Length > 0 ? (int?)ids[0] : null;

    // The rope_scaling / rope_parameters rule, or null for plain RoPE ("default", or a block that names no rule).
    // An unknown rule throws (NotSupportedException) instead of loading a model that silently disagrees with the
    // checkpoint.
    private static RotaryScaling? ParseRopeScaling(JObject? block, int maxPositions, int? configOriginalMaxPositions)
    {
        if (block is null)
            return null;
        string type = ((string?)block["rope_type"] ?? (string?)block["type"] ?? string.Empty).Trim();
        if (type.Length == 0 || string.Equals(type, "default", StringComparison.OrdinalIgnoreCase))
            return null;
        return new RotaryScaling(block, maxPositions, configOriginalMaxPositions);
    }

    private static double? OptionalDouble(JObject root, string key)
    {
        var token = root[key];
        if (token is null || token.Type == JTokenType.Null)
            return null;
        return (double)token;
    }
}
