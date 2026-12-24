using AiDotNet.Enums;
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
