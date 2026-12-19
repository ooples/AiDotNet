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
/// The attention settings of a <see cref="UNetNoisePredictor{T}"/>, as LDM's <c>UNetModel</c> and diffusers'
/// <c>UNet2DConditionModel</c> configure them.
/// </summary>
public sealed class UNetAttentionOptions
{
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
}
