namespace AiDotNet.NeuralNetworks;

/// <summary>
/// The parameter names of a published vision transformer, so one <see cref="VisionTower{T}"/> loads every checkpoint
/// layout. <c>{0}</c> is the block's index; a name of a part the tower does not have is never read.
/// </summary>
internal sealed record VisionTowerNames
{
    public string PatchEmbedding { get; init; } = "embeddings.patch_embedding";

    public string ClassToken { get; init; } = "embeddings.class_embedding";

    public string RegisterTokens { get; init; } = "embeddings.register_tokens";

    public string MaskToken { get; init; } = "embeddings.mask_token";

    public string Positions { get; init; } = "embeddings.position_embedding.weight";

    public string PreNorm { get; init; } = "pre_layrnorm";

    public string Norm1 { get; init; } = "encoder.layers.{0}.layer_norm1";

    public string Query { get; init; } = "encoder.layers.{0}.self_attn.q_proj";

    public string Key { get; init; } = "encoder.layers.{0}.self_attn.k_proj";

    public string Value { get; init; } = "encoder.layers.{0}.self_attn.v_proj";

    /// <summary>One projection that holds the query, key and value rows in this order, instead of the three.</summary>
    public string? QueryKeyValue { get; init; }

    public string Output { get; init; } = "encoder.layers.{0}.self_attn.out_proj";

    public string QueryNorm { get; init; } = "encoder.layers.{0}.attn.q_norm";

    public string KeyNorm { get; init; } = "encoder.layers.{0}.attn.k_norm";

    public string Scale1 { get; init; } = "encoder.layers.{0}.layer_scale1";

    public string Norm2 { get; init; } = "encoder.layers.{0}.layer_norm2";

    public string Gate { get; init; } = "encoder.layers.{0}.mlp.gate_proj";

    /// <summary>One projection that holds the gate and up rows in this order, instead of the two.</summary>
    public string? GateAndUp { get; init; }

    public string Up { get; init; } = "encoder.layers.{0}.mlp.fc1";

    public string FeedForwardNorm { get; init; } = "encoder.layers.{0}.mlp.norm";

    public string Down { get; init; } = "encoder.layers.{0}.mlp.fc2";

    public string Scale2 { get; init; } = "encoder.layers.{0}.layer_scale2";

    public string FinalNorm { get; init; } = "post_layernorm";

    /// <summary>The attention-pooling head's prefix (<c>probe</c>, <c>attention</c>, <c>layernorm</c>, <c>mlp</c>).</summary>
    public string Head { get; init; } = "head";

    public string Projection { get; init; } = "visual_projection.weight";

    /// <summary>The stored shape of the class, register and mask tokens and the positions, from the row count and width.</summary>
    public Func<string, int, int, int[]> TokenShape { get; init; } = (_, rows, width) => new[] { 1, rows, width };

    /// <summary>Hugging Face's <c>CLIPVisionModel</c> after its <c>vision_model.</c> prefix.</summary>
    public static VisionTowerNames Clip { get; } = new()
    {
        TokenShape = (name, rows, width) => name.EndsWith("class_embedding", StringComparison.Ordinal) ? new[] { width } : new[] { rows, width },
    };

    /// <summary>Hugging Face's <c>SiglipVisionModel</c> after its <c>vision_model.</c> prefix.</summary>
    public static VisionTowerNames Siglip { get; } = new() { TokenShape = (_, rows, width) => new[] { rows, width } };

    /// <summary>Hugging Face's <c>Dinov2Model</c> and <c>Dinov2WithRegistersModel</c>.</summary>
    public static VisionTowerNames Dinov2 { get; } = new()
    {
        PatchEmbedding = "embeddings.patch_embeddings.projection",
        ClassToken = "embeddings.cls_token",
        Positions = "embeddings.position_embeddings",
        Norm1 = "encoder.layer.{0}.norm1",
        Query = "encoder.layer.{0}.attention.attention.query",
        Key = "encoder.layer.{0}.attention.attention.key",
        Value = "encoder.layer.{0}.attention.attention.value",
        Output = "encoder.layer.{0}.attention.output.dense",
        Scale1 = "encoder.layer.{0}.layer_scale1.lambda1",
        Norm2 = "encoder.layer.{0}.norm2",
        Up = "encoder.layer.{0}.mlp.fc1",
        Down = "encoder.layer.{0}.mlp.fc2",
        Scale2 = "encoder.layer.{0}.layer_scale2.lambda1",
        FinalNorm = "layernorm",
        TokenShape = (name, rows, width) => name.EndsWith("mask_token", StringComparison.Ordinal) ? new[] { rows, width } : new[] { 1, rows, width },
    };

    /// <summary>The DINOv2 checkpoints with a gated feed-forward block (ViT-g).</summary>
    public static VisionTowerNames Dinov2Gated { get; } = Dinov2 with
    {
        GateAndUp = "encoder.layer.{0}.mlp.weights_in",
        Down = "encoder.layer.{0}.mlp.weights_out",
    };

    /// <summary>The original DINOv2 code's checkpoints (<c>dinov2_vitb14_pretrain.pth</c>).</summary>
    public static VisionTowerNames Dinov2Original => Timm with
    {
        RegisterTokens = "register_tokens",
        TokenShape = (name, rows, width) => name == "mask_token" ? new[] { rows, width } : new[] { 1, rows, width },
    };

    /// <summary>The same with a gated feed-forward block (ViT-g).</summary>
    public static VisionTowerNames Dinov2OriginalGated => Dinov2Original with
    {
        GateAndUp = "blocks.{0}.mlp.w12",
        Down = "blocks.{0}.mlp.w3",
    };

    /// <summary>Hugging Face's <c>DINOv3ViTModel</c>.</summary>
    public static VisionTowerNames Dinov3 { get; } = new()
    {
        PatchEmbedding = "embeddings.patch_embeddings",
        ClassToken = "embeddings.cls_token",
        Norm1 = "layer.{0}.norm1",
        Query = "layer.{0}.attention.q_proj",
        Key = "layer.{0}.attention.k_proj",
        Value = "layer.{0}.attention.v_proj",
        Output = "layer.{0}.attention.o_proj",
        Scale1 = "layer.{0}.layer_scale1.lambda1",
        Norm2 = "layer.{0}.norm2",
        Gate = "layer.{0}.mlp.gate_proj",
        Up = "layer.{0}.mlp.up_proj",
        Down = "layer.{0}.mlp.down_proj",
        Scale2 = "layer.{0}.layer_scale2.lambda1",
        FinalNorm = "norm",
    };

    /// <summary>The original ViT and DINOv2 code and timm (<c>blocks.0.attn.qkv</c>).</summary>
    public static VisionTowerNames Timm { get; } = new()
    {
        PatchEmbedding = "patch_embed.proj",
        ClassToken = "cls_token",
        RegisterTokens = "reg_token",
        MaskToken = "mask_token",
        Positions = "pos_embed",
        PreNorm = "norm_pre",
        Norm1 = "blocks.{0}.norm1",
        QueryKeyValue = "blocks.{0}.attn.qkv",
        Output = "blocks.{0}.attn.proj",
        QueryNorm = "blocks.{0}.attn.q_norm",
        KeyNorm = "blocks.{0}.attn.k_norm",
        Scale1 = "blocks.{0}.ls1.gamma",
        Norm2 = "blocks.{0}.norm2",
        Up = "blocks.{0}.mlp.fc1",
        Down = "blocks.{0}.mlp.fc2",
        Scale2 = "blocks.{0}.ls2.gamma",
        FinalNorm = "norm",
    };

    /// <summary>InternViT inside the InternVL checkpoints, after their <c>vision_model.</c> prefix. It has no final norm.</summary>
    public static VisionTowerNames InternVit { get; } = new()
    {
        Positions = "embeddings.position_embedding",
        Norm1 = "encoder.layers.{0}.norm1",
        QueryKeyValue = "encoder.layers.{0}.attn.qkv",
        Output = "encoder.layers.{0}.attn.proj",
        QueryNorm = "encoder.layers.{0}.attn.q_norm",
        KeyNorm = "encoder.layers.{0}.attn.k_norm",
        Scale1 = "encoder.layers.{0}.ls1",
        Norm2 = "encoder.layers.{0}.norm2",
        Up = "encoder.layers.{0}.mlp.fc1",
        Down = "encoder.layers.{0}.mlp.fc2",
        Scale2 = "encoder.layers.{0}.ls2",
    };

    /// <summary>timm's EVA-02 (<c>eva02_large_patch14_224</c>), whose query, key and value are separate.</summary>
    public static VisionTowerNames Eva02 { get; } = Timm with
    {
        QueryKeyValue = null,
        Query = "blocks.{0}.attn.q_proj",
        Key = "blocks.{0}.attn.k_proj",
        Value = "blocks.{0}.attn.v_proj",
        Gate = "blocks.{0}.mlp.fc1_g",
        Up = "blocks.{0}.mlp.fc1_x",
        FeedForwardNorm = "blocks.{0}.mlp.norm",
    };
}
