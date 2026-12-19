using AiDotNet.Diffusion.Attention;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>
/// How a <see cref="UNetNoisePredictor{T}"/> level attends.
/// </summary>
public enum UNetAttentionKind
{
    /// <summary>
    /// LDM's <c>SpatialTransformer</c> (diffusers <c>Transformer2DModel</c>): GroupNorm, projection, transformer blocks
    /// with self-attention, cross-attention and a feed-forward, projection, residual. What Stable Diffusion, SDXL and
    /// their derivatives use.
    /// </summary>
    SpatialTransformer,

    /// <summary>
    /// A residual self-attention block followed by a cross-attention block, with no feed-forward or projections: the
    /// ADM / DDPM style attention this U-Net used before it had the spatial transformer.
    /// </summary>
    SelfThenCrossAttention
}

/// <summary>
/// Architecture settings of a <see cref="UNetNoisePredictor{T}"/> beyond its widths and levels, as LDM's
/// <c>UNetModel</c> and diffusers' <c>UNet2DConditionModel</c> configure them: the attention module and SDXL's added
/// embedding.
/// </summary>
public sealed class UNetArchitectureOptions
{
    /// <summary>
    /// SDXL base's U-Net attention (diffusers stable-diffusion-xl-base-1.0 unet/config.json): transformer depth
    /// [1, 2, 10] over channel multipliers [1, 2, 4] (level 0 has no attention), linear projections and 64-wide heads.
    /// </summary>
    /// <param name="additionEmbeddingInputDim">
    /// The added-condition embedding's input width (2816 for SDXL base: pooled 1280 + 6 x 256), or null for a model
    /// that does not feed SDXL's size and crop conditions.
    /// </param>
    /// <param name="headCount">
    /// A head count the caller chose, which then applies at every level; null (default) for SDXL's 64-wide heads.
    /// </param>
    /// <returns>A new options object.</returns>
    public static UNetArchitectureOptions StableDiffusionXL(int? additionEmbeddingInputDim = null, int? headCount = null) => new()
    {
        TransformerDepth = new[] { 1, 2, 10 },
        LinearProjection = true,
        HeadDim = headCount is null ? 64 : null,
        AdditionEmbeddingInputDim = additionEmbeddingInputDim
    };

    /// <summary>
    /// Stable Diffusion 2.x's U-Net attention (diffusers stable-diffusion-2-1 unet/config.json): depth 1, linear
    /// projections and 64-wide heads (attention_head_dim [5, 10, 20, 20]).
    /// </summary>
    /// <param name="headCount">
    /// A head count the caller chose, which then applies at every level; null (default) for SD 2's 64-wide heads.
    /// </param>
    /// <returns>A new options object.</returns>
    public static UNetArchitectureOptions StableDiffusion2(int? headCount = null) => new()
    {
        LinearProjection = true,
        HeadDim = headCount is null ? 64 : null
    };

    /// <summary>The attention module at each attending level. Default: the LDM spatial transformer.</summary>
    public UNetAttentionKind Kind { get; set; } = UNetAttentionKind.SpatialTransformer;

    /// <summary>
    /// Transformer blocks per spatial transformer, one entry per U-Net level (diffusers
    /// <c>transformer_layers_per_block</c>; SDXL [1, 2, 10]). Null means one block at every level. The middle block
    /// uses the last entry.
    /// </summary>
    public int[]? TransformerDepth { get; set; }

    /// <summary>The transformer feed-forward. Default GEGLU, as LDM and diffusers.</summary>
    public LdmFeedForwardType FeedForward { get; set; } = LdmFeedForwardType.Geglu;

    /// <summary>The feed-forward hidden width as a multiple of the channels. Default 4.</summary>
    public int FeedForwardMultiplier { get; set; } = 4;

    /// <summary>
    /// Linear token projections in and out of the transformer (SD 2.x, SDXL: <c>use_linear_projection=True</c>)
    /// instead of 1x1 convolutions (SD 1.x). Default false.
    /// </summary>
    public bool LinearProjection { get; set; }

    /// <summary>
    /// Channels per attention head (diffusers <c>attention_head_dim</c> when it is a width, as in SDXL's 64). When
    /// set, a level with C channels has C / HeadDim heads; when null the predictor's head count is used.
    /// </summary>
    public int? HeadDim { get; set; }

    /// <summary>
    /// Input width of SDXL's added-condition embedding (diffusers <c>projection_class_embeddings_input_dim</c>, 2816 for
    /// SDXL base: the 1280-wide pooled text embedding plus six 256-wide size and crop sinusoids). When set, the U-Net
    /// owns <c>add_embedding</c> = Linear(dim, 4·base), SiLU, Linear(4·base, 4·base), and
    /// <see cref="UNetNoisePredictor{T}.ProjectAddedConditions"/> maps the raw conditions to the vector added to the
    /// time embedding. Null (default) for models without it.
    /// </summary>
    public int? AdditionEmbeddingInputDim { get; set; }

    /// <summary>
    /// The decoder's 2x upsampling. Default <see cref="UNetUpsampleKind.NearestConvolution"/>, LDM's and diffusers'.
    /// </summary>
    public UNetUpsampleKind Upsample { get; set; } = UNetUpsampleKind.NearestConvolution;
}

/// <summary>
/// How a <see cref="UNetNoisePredictor{T}"/> decoder doubles its resolution.
/// </summary>
public enum UNetUpsampleKind
{
    /// <summary>Nearest-neighbour 2x then a 3x3 convolution (LDM <c>Upsample(use_conv=True)</c>, diffusers
    /// <c>Upsample2D</c>): 9·C² + C parameters.</summary>
    NearestConvolution,

    /// <summary>A 4x4, stride-2 transposed convolution: 16·C² + C parameters. This library's earlier layout.</summary>
    TransposedConvolution
}
