using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tokenization.Interfaces;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Diffusion.Conditioning;

/// <summary>The sizes of a CLIP text encoder, under Hugging Face's <c>CLIPTextConfig</c> meanings.</summary>
internal sealed record ClipTextConfiguration(
    int VocabularySize, int HiddenSize, int IntermediateSize, int NumLayers, int NumHeads, int MaxPositions,
    bool QuickGelu, double LayerNormEpsilon, double AttentionDropout, int ProjectionSize, int EndTokenId,
    bool Siglip = false)
{
    /// <summary>
    /// The configuration of SigLIP's text encoder for an image tower of size Base (0), Large (1) or So400M (2):
    /// <c>google/siglip-*</c> with 32000 tokens, <c>google/siglip2-*</c> with 256000.
    /// </summary>
    public static ClipTextConfiguration PublishedSiglip(int size, int vocabularySize)
    {
        var (hidden, intermediate, layers, heads) = size switch
        {
            0 => (768, 3072, 12, 12),
            1 => (1024, 4096, 24, 16),
            2 => (1152, 4304, 27, 16),
            _ => throw new ArgumentOutOfRangeException(nameof(size), size, "Unknown SigLIP variant."),
        };
        return new ClipTextConfiguration(vocabularySize, hidden, intermediate, layers, heads, 64, false, 1e-6, 0.0, hidden, 1, true);
    }

    /// <summary>Reads a <c>config.json</c> of a SigLIP (2) model or of its text encoder alone.</summary>
    public static ClipTextConfiguration SiglipFromJson(JObject root)
    {
        var text = root["text_config"] as JObject ?? root;
        string type = (string?)root["model_type"] ?? string.Empty;
        if (type is not ("siglip" or "siglip_text_model" or "siglip2" or "siglip2_text_model"))
            throw new NotSupportedException($"A SigLIP text encoder cannot load a checkpoint of model_type '{type}'.");
        string activation = (string?)text["hidden_act"] ?? "gelu_pytorch_tanh";
        if (activation != "gelu_pytorch_tanh")
            throw new NotSupportedException($"SigLIP text encoders with hidden_act '{activation}' are not supported (gelu_pytorch_tanh).");
        // SiglipTextConfig's own defaults fill what the file omits.
        int hidden = (int?)text["hidden_size"] ?? 768;
        return new ClipTextConfiguration(
            (int?)text["vocab_size"] ?? 32000,
            hidden,
            (int?)text["intermediate_size"] ?? 3072,
            (int?)text["num_hidden_layers"] ?? 12,
            (int?)text["num_attention_heads"] ?? 12,
            (int?)text["max_position_embeddings"] ?? 64,
            false,
            (double?)text["layer_norm_eps"] ?? 1e-6,
            (double?)text["attention_dropout"] ?? 0.0,
            (int?)text["projection_size"] ?? hidden,
            1,
            true);
    }

    /// <summary>This configuration with the sizes <paramref name="options"/> set.</summary>
    /// <param name="options">The conditioner's options.</param>
    /// <param name="tokenizer">Its tokenizer; every id it can produce needs a row.</param>
    public ClipTextConfiguration With(IClipTextOptions options, ITokenizer tokenizer)
    {
        int hidden = options.HiddenSize ?? HiddenSize;
        int heads = options.NumHeads ?? NumHeads;
        // Every other size shows in a stored tensor's shape, which loading checks.
        if (options.FromCheckpoint) TextEncoderSizes.RequireStored(nameof(options.NumHeads), options.NumHeads, NumHeads);
        if (hidden % heads != 0)
            throw new ArgumentException($"HiddenSize ({hidden}) must be divisible by NumHeads ({heads}).", nameof(options));
        return this with
        {
            HiddenSize = hidden,
            NumHeads = heads,
            NumLayers = options.NumLayers ?? NumLayers,
            // An overridden width keeps the published ratio: four, or slightly less for SigLIP So400M.
            IntermediateSize = options.IntermediateSize ?? Math.Max(1, checked((int)((long)IntermediateSize * hidden / HiddenSize))),
            // SigLIP's head keeps the width; CLIP's projection has one of its own.
            ProjectionSize = options.ProjectionSize ?? (Siglip && options.HiddenSize is not null ? hidden : ProjectionSize),
            VocabularySize = TextEncoderVocabulary.Rows(options.VocabularySize, VocabularySize, options.FromCheckpoint, tokenizer),
            MaxPositions = options.MaxSequenceLength ?? MaxPositions,
            LayerNormEpsilon = options.LayerNormEpsilon ?? LayerNormEpsilon,
            AttentionDropout = options.AttentionDropout ?? AttentionDropout,
        };
    }

    /// <summary>
    /// The configuration of <paramref name="variant"/>'s published checkpoint: openai/clip-vit-large-patch14,
    /// laion/CLIP-ViT-H-14-laion2B-s32B-b79K, stabilityai/stable-diffusion-x4-upscaler's text_encoder and
    /// laion/CLIP-ViT-bigG-14-laion2B-39B-b160k.
    /// </summary>
    public static ClipTextConfiguration Published(CLIPVariant variant)
    {
        var (hidden, layers, heads, projection) = variant switch
        {
            CLIPVariant.ViTL14 => (768, 12, 12, 768),
            CLIPVariant.ViTH14 => (1024, 24, 16, 1024),
            CLIPVariant.StableDiffusionX4Upscaler => (1024, 23, 16, 512),
            CLIPVariant.ViTBigG14 => (1280, 32, 20, 1280),
            _ => throw new ArgumentOutOfRangeException(nameof(variant), variant, "Unknown CLIP variant."),
        };
        return new ClipTextConfiguration(49408, hidden, 4 * hidden, layers, heads, 77,
            QuickGelu: variant == CLIPVariant.ViTL14, 1e-5, 0.0, projection, LegacyEndTokenId);
    }

    /// <summary>The encoder layer of this configuration, with Hugging Face's initialization.</summary>
    public ClipTextEncoderLayer<T> CreateLayer<T>() => new(VocabularySize, MaxPositions, HiddenSize, IntermediateSize, NumLayers,
        NumHeads, QuickGelu, Siglip, LayerNormEpsilon, AttentionDropout);

    /// <summary>The <c>eos_token_id</c> of configs written before transformers #24773. It is not CLIP's end token
    /// (49407); transformers then reads the position of the largest id instead.</summary>
    public const int LegacyEndTokenId = 2;

    /// <summary>Reads a <c>config.json</c> of a CLIP text model, or the <c>text_config</c> of a whole CLIP model.</summary>
    public static ClipTextConfiguration FromJson(JObject root)
    {
        var text = root["text_config"] as JObject ?? root;
        string type = (string?)root["model_type"] ?? (string?)text["model_type"] ?? string.Empty;
        if (type is not ("clip" or "clip_text_model"))
            throw new NotSupportedException($"A CLIP text encoder cannot load a checkpoint of model_type '{type}'.");
        string activation = (string?)text["hidden_act"] ?? "quick_gelu";
        if (activation is not ("quick_gelu" or "gelu"))
            throw new NotSupportedException($"CLIP text encoders with hidden_act '{activation}' are not supported (quick_gelu or gelu).");
        // CLIPTextConfig's own defaults fill what the file omits.
        return new ClipTextConfiguration(
            (int?)text["vocab_size"] ?? 49408,
            (int?)text["hidden_size"] ?? 512,
            (int?)text["intermediate_size"] ?? 2048,
            (int?)text["num_hidden_layers"] ?? 12,
            (int?)text["num_attention_heads"] ?? 8,
            (int?)text["max_position_embeddings"] ?? 77,
            activation == "quick_gelu",
            (double?)text["layer_norm_eps"] ?? 1e-5,
            (double?)text["attention_dropout"] ?? 0.0,
            (int?)root["projection_dim"] ?? 512,
            (int?)text["eos_token_id"] ?? 49407);
    }
}

/// <summary>Options that can name a published text encoder.</summary>
internal interface IPretrainedTextOptions
{
    AiDotNet.ModelLoading.Pretrained.PretrainedSource? Pretrained { get; }
    bool FromCheckpoint { get; }
}

/// <summary>The sizes a CLIP-style text encoder's options may override.</summary>
internal interface IClipTextOptions : IPretrainedTextOptions
{
    int? HiddenSize { get; }
    int? NumLayers { get; }
    int? NumHeads { get; }
    int? IntermediateSize { get; }
    int? ProjectionSize { get; }
    int? VocabularySize { get; }
    int? MaxSequenceLength { get; }
    double? LayerNormEpsilon { get; }
    double? AttentionDropout { get; }
}

/// <summary>The sizes a T5 text encoder's options may override.</summary>
internal interface IT5TextOptions : IPretrainedTextOptions
{
    int? HiddenSize { get; }
    int? NumLayers { get; }
    int? NumHeads { get; }
    int? FeedForwardSize { get; }
    int? KeyValueSize { get; }
    int? VocabularySize { get; }
    int? RelativeAttentionBuckets { get; }
    int? RelativeAttentionMaxDistance { get; }
    double? LayerNormEpsilon { get; }
    double? DropoutRate { get; }
}

/// <summary>The sizes the options of a text encoder built on the shared language decoder may override.</summary>
internal interface IDecoderTextOptions : IPretrainedTextOptions
{
    int? HiddenSize { get; }
    int? NumLayers { get; }
    int? NumHeads { get; }
    int? NumKvHeads { get; }
    int? HeadSize { get; }
    int? IntermediateSize { get; }
    int? VocabularySize { get; }
    int? MaxSequenceLength { get; }
    double? RopeTheta { get; }
    double? LayerNormEpsilon { get; }
    double? AttentionDropout { get; }
}

/// <summary>The published configurations of the text encoders that are language decoders without their head.</summary>
internal static class DecoderTextConfiguration
{
    /// <summary><c>Qwen/Qwen2-1.5B</c> and <c>Qwen/Qwen2-7B</c>.</summary>
    public static DecoderConfiguration Published(Qwen2Variant variant) => (variant switch
    {
        Qwen2Variant.OnePointFiveB => new DecoderConfiguration(151936, 1536, 8960, 28, 12, 2, 128, 131072, 1e6, 1e-6),
        Qwen2Variant.SevenB => new DecoderConfiguration(152064, 3584, 18944, 28, 28, 4, 128, 131072, 1e6, 1e-6),
        _ => throw new ArgumentOutOfRangeException(nameof(variant), variant, "Unknown Qwen2 variant."),
    }) with { QueryKeyValueBias = true };

    /// <summary><c>google/gemma-2b</c> and <c>google/gemma-7b</c>.</summary>
    public static DecoderConfiguration Published(GemmaVariant variant) => (variant switch
    {
        GemmaVariant.TwoB => new DecoderConfiguration(256000, 2048, 16384, 18, 8, 1, 256, 8192, 1e4, 1e-6),
        GemmaVariant.SevenB => new DecoderConfiguration(256000, 3072, 24576, 28, 16, 16, 256, 8192, 1e4, 1e-6),
        _ => throw new ArgumentOutOfRangeException(nameof(variant), variant, "Unknown Gemma variant."),
    }) with { Activation = "gelu_pytorch_tanh", ScaleEmbedding = true, NormAddsOne = true };

    /// <summary><c>THUDM/chatglm3-6b</c>.</summary>
    public static DecoderConfiguration Published(ChatGLM3Variant variant) => variant == ChatGLM3Variant.SixB
        ? new DecoderConfiguration(65024, 4096, 13696, 28, 32, 2, 128, 8192, 1e4, 1e-5) { QueryKeyValueBias = true, ChatGlm = true }
        : throw new ArgumentOutOfRangeException(nameof(variant), variant, "Unknown ChatGLM3 variant.");

    /// <summary>Reads the <c>config.json</c> of a <c>qwen2</c> or <c>gemma</c> model.</summary>
    public static DecoderConfiguration FromJson(JObject root, string modelType)
    {
        RequireType(root, modelType);
        bool gemma = modelType == "gemma";
        var decoder = DecoderConfiguration.From(HuggingFaceConfig.Parse(root.ToString()), !gemma, gemma, gemma);
        // Gemma's configuration calls its tanh GELU "gelu", for historical reasons, or omits the name.
        return gemma && decoder.Activation is "gelu" or "silu" && root["hidden_act"]?.ToString() != "silu"
            ? decoder with { Activation = "gelu_pytorch_tanh" }
            : decoder;
    }

    /// <summary>Reads ChatGLM3's <c>config.json</c>, which has names of its own.</summary>
    public static DecoderConfiguration ChatGlmFromJson(JObject root)
    {
        RequireType(root, "chatglm");
        void Only(string name, bool supported, bool standard)
        {
            if (((bool?)root[name] ?? standard) != supported)
                throw new NotSupportedException($"ChatGLM3 text encoders with {name} {(supported ? "off" : "on")} are not supported.");
        }
        // The second value is ChatGLMConfig's default.
        Only("rmsnorm", true, true);
        Only("post_layer_norm", true, true);
        Only("original_rope", true, true);
        Only("add_bias_linear", false, false);
        Only("apply_residual_connection_post_layernorm", false, false);
        int Size(string name, int standard) => (int?)root[name] ?? standard;
        int heads = Size("num_attention_heads", 32);
        return new DecoderConfiguration(Size("padded_vocab_size", 65024), Size("hidden_size", 4096), Size("ffn_hidden_size", 13696),
            Size("num_layers", 28), heads, (bool?)root["multi_query_attention"] ?? false ? Size("multi_query_group_num", 1) : heads,
            Size("kv_channels", 128), Size("seq_length", 2048), 1e4, (double?)root["layernorm_epsilon"] ?? 1e-5)
        {
            QueryKeyValueBias = (bool?)root["add_qkv_bias"] ?? false,
            ChatGlm = true,
            AttentionDropout = (double?)root["attention_dropout"] ?? 0.0,
        };
    }

    /// <summary>Refuses a variant that was chosen when the checkpoint holds a model of another size.</summary>
    /// <param name="stored">The checkpoint's configuration.</param>
    /// <param name="variant">The chosen variant's name.</param>
    /// <param name="published">The chosen variant's configuration.</param>
    public static DecoderConfiguration RequireVariant(this DecoderConfiguration stored, string variant, DecoderConfiguration published)
    {
        if (stored.HiddenSize != published.HiddenSize || stored.NumLayers != published.NumLayers)
            throw new ArgumentException(
                $"The options' Variant is {variant} ({published.NumLayers} layers of width {published.HiddenSize}), but the Pretrained "
                + $"source holds {stored.NumLayers} layers of width {stored.HiddenSize}. Leave Variant at its default, or name that variant's source.");
        return stored;
    }

    /// <summary><paramref name="published"/> with the settings <paramref name="options"/> hold. Sizes describe the stored
    /// weights, so with a checkpoint they must equal its own; the rotary base, epsilon and dropout may differ.</summary>
    public static DecoderConfiguration With(this DecoderConfiguration published, IDecoderTextOptions options, ITokenizer tokenizer)
    {
        if (options.FromCheckpoint)
        {
            // Some of these leave every tensor's shape as it is (3 heads of 8 or 6 of 4), so loading alone would not notice.
            TextEncoderSizes.RequireStored(nameof(options.HiddenSize), options.HiddenSize, published.HiddenSize);
            TextEncoderSizes.RequireStored(nameof(options.NumLayers), options.NumLayers, published.NumLayers);
            TextEncoderSizes.RequireStored(nameof(options.NumHeads), options.NumHeads, published.NumHeads);
            TextEncoderSizes.RequireStored(nameof(options.NumKvHeads), options.NumKvHeads, published.NumKvHeads);
            TextEncoderSizes.RequireStored(nameof(options.HeadSize), options.HeadSize, published.HeadSize);
            TextEncoderSizes.RequireStored(nameof(options.IntermediateSize), options.IntermediateSize, published.IntermediateSize);
            TextEncoderSizes.RequireStored(nameof(options.VocabularySize), options.VocabularySize, published.VocabularySize);
            if (options.MaxSequenceLength > published.MaxPositions)
                throw new ArgumentException(
                    $"MaxSequenceLength is {options.MaxSequenceLength}, but the Pretrained source's context is {published.MaxPositions} tokens.",
                    nameof(options));
        }
        int hidden = options.HiddenSize ?? published.HiddenSize;
        int heads = options.NumHeads ?? published.NumHeads;
        int keyHeads = options.NumKvHeads ?? published.NumKvHeads;
        if (heads % keyHeads != 0)
            throw new ArgumentException($"NumHeads ({heads}) must be divisible by NumKvHeads ({keyHeads}).", nameof(options));
        // Repeating the published width or heads keeps the published head size, which need not be their quotient.
        bool resized = hidden != published.HiddenSize || heads != published.NumHeads;
        if (options.HeadSize is null && resized && hidden % heads != 0)
            throw new ArgumentException($"HiddenSize ({hidden}) must be divisible by NumHeads ({heads}), or set HeadSize.", nameof(options));
        int head = options.HeadSize ?? (resized ? hidden / heads : published.HeadSize);
        // Rotation turns pairs of lanes, and ChatGLM rotates half of each head.
        int multiple = published.ChatGlm ? 4 : 2;
        if (head % multiple != 0)
            throw new ArgumentException($"The head size ({head}) must be a multiple of {multiple}.", nameof(options));
        int layers = options.NumLayers ?? published.NumLayers;
        return published with
        {
            HiddenSize = hidden,
            NumHeads = heads,
            NumKvHeads = keyHeads,
            HeadSize = head,
            NumLayers = layers,
            IntermediateSize = options.IntermediateSize
                ?? Math.Max(1, checked((int)((long)published.IntermediateSize * hidden / published.HiddenSize))),
            VocabularySize = TextEncoderVocabulary.Rows(options.VocabularySize, published.VocabularySize, options.FromCheckpoint, tokenizer),
            RopeTheta = options.RopeTheta ?? published.RopeTheta,
            NormEpsilon = options.LayerNormEpsilon ?? published.NormEpsilon,
            AttentionDropout = options.AttentionDropout ?? published.AttentionDropout,
            SlidingWindows = published.SlidingWindows is { } windows
                ? Enumerable.Range(0, layers).Select(i => windows[Math.Min(i, windows.Count - 1)]).ToArray()
                : null,
        };
    }

    private static void RequireType(JObject root, string expected)
    {
        string type = (string?)root["model_type"] ?? string.Empty;
        if (type != expected)
            throw new NotSupportedException($"This text encoder needs a checkpoint of model_type '{expected}', not '{type}'.");
    }
}

internal static class TextEncoderSizes
{
    /// <summary>Throws when the option <paramref name="name"/> is set to another value than the checkpoint has.</summary>
    public static void RequireStored(string name, int? chosen, int stored)
    {
        if (chosen is { } value && value != stored)
            throw new ArgumentException(
                $"{name} is {value}, but the Pretrained source was published with {stored}. Leave {name} null to use the stored "
                + "weights, or leave Pretrained null to build an untrained encoder of this size.");
    }
}

internal static class TextEncoderVocabulary
{
    /// <summary>The rows of the token table. A published table has rows to spare; without a checkpoint, a tokenizer with
    /// more ids than that gets a row for each.</summary>
    public static int Rows(int? chosen, int published, bool fromCheckpoint, ITokenizer tokenizer)
    {
        int ids = tokenizer.VocabularySize;
        int rows = chosen ?? (fromCheckpoint ? published : Math.Max(published, ids));
        if (rows < ids) throw new ArgumentException($"The encoder has {rows} token rows, but the tokenizer has {ids} ids.");
        return rows;
    }
}

/// <summary>The sizes of a T5 encoder, under Hugging Face's <c>T5Config</c> meanings.</summary>
internal sealed record T5TextConfiguration(
    int VocabularySize, int HiddenSize, int FeedForwardSize, int KeyValueSize, int NumLayers, int NumHeads,
    bool GatedFeedForward, int RelativeBuckets, int RelativeMaxDistance, double LayerNormEpsilon, double Dropout)
{
    /// <summary>The configuration of <c>google/t5-v1_1-*</c> for <paramref name="variant"/>.</summary>
    public static T5TextConfiguration Published(T5Variant variant)
    {
        var (hidden, feedForward, layers, heads) = variant switch
        {
            T5Variant.Small => (512, 1024, 8, 6),
            T5Variant.Base => (768, 2048, 12, 12),
            T5Variant.Large => (1024, 2816, 24, 16),
            T5Variant.XL => (2048, 5120, 24, 32),
            T5Variant.XXL => (4096, 10240, 24, 64),
            _ => throw new ArgumentOutOfRangeException(nameof(variant), variant, "Unknown T5 variant."),
        };
        return new T5TextConfiguration(32128, hidden, feedForward, 64, layers, heads, true, 32, 128, 1e-6, 0.1);
    }

    /// <summary>This configuration with the sizes <paramref name="options"/> set.</summary>
    /// <param name="options">The conditioner's options.</param>
    /// <param name="tokenizer">Its tokenizer; every id it can produce needs a row.</param>
    public T5TextConfiguration With(IT5TextOptions options, ITokenizer tokenizer)
    {
        int hidden = options.HiddenSize ?? HiddenSize;
        return this with
        {
            HiddenSize = hidden,
            NumLayers = options.NumLayers ?? NumLayers,
            // The heads times their width need not equal the hidden width: T5 v1.1 Small has 6 heads of 64 at width 512.
            NumHeads = options.NumHeads ?? NumHeads,
            KeyValueSize = options.KeyValueSize ?? KeyValueSize,
            FeedForwardSize = options.FeedForwardSize ?? Math.Max(1, checked((int)((long)FeedForwardSize * hidden / HiddenSize))),
            VocabularySize = TextEncoderVocabulary.Rows(options.VocabularySize, VocabularySize, options.FromCheckpoint, tokenizer),
            RelativeBuckets = options.RelativeAttentionBuckets ?? RelativeBuckets,
            RelativeMaxDistance = options.RelativeAttentionMaxDistance ?? RelativeMaxDistance,
            LayerNormEpsilon = options.LayerNormEpsilon ?? LayerNormEpsilon,
            Dropout = options.DropoutRate ?? Dropout,
        };
    }

    /// <summary>The encoder layer of this configuration, with Hugging Face's initialization.</summary>
    public T5TextEncoderLayer<T> CreateLayer<T>() => new(VocabularySize, HiddenSize, FeedForwardSize, KeyValueSize, NumLayers,
        NumHeads, GatedFeedForward, RelativeBuckets, RelativeMaxDistance, LayerNormEpsilon, Dropout);

    /// <summary>Reads a T5 <c>config.json</c>.</summary>
    public static T5TextConfiguration FromJson(JObject root)
    {
        string type = (string?)root["model_type"] ?? string.Empty;
        if (type is not ("t5" or "mt5"))
            throw new NotSupportedException($"A T5 text encoder cannot load a checkpoint of model_type '{type}'.");
        string projection = (string?)root["feed_forward_proj"] ?? (type == "mt5" ? "gated-gelu" : "relu");
        if (projection is not ("relu" or "gated-gelu"))
            throw new NotSupportedException($"T5 encoders with feed_forward_proj '{projection}' are not supported (relu or gated-gelu).");
        int Required(string name) => (int?)root[name]
            ?? throw new InvalidDataException($"The T5 configuration has no '{name}'.");
        return new T5TextConfiguration(Required("vocab_size"), Required("d_model"), Required("d_ff"), Required("d_kv"),
            Required("num_layers"), Required("num_heads"), projection == "gated-gelu",
            (int?)root["relative_attention_num_buckets"] ?? 32,
            (int?)root["relative_attention_max_distance"] ?? 128,
            (double?)root["layer_norm_epsilon"] ?? 1e-6,
            (double?)root["dropout_rate"] ?? 0.1);
    }
}
