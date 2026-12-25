namespace AiDotNet.Enums;

/// <summary>
/// Defines the backbone size variants for MixedQueryTransformer (MQ-Former).
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> MixedQueryTransformer uses dynamic query melding to scale across diverse
/// datasets. Instance queries and stuff queries are fused via cross-attention, enabling
/// strong generalization across multiple segmentation benchmarks.
/// </para>
/// <para>
/// <b>Technical Details:</b> Extends mask-based segmentation with a dynamic query melding
/// mechanism. Instance and stuff queries interact through cross-attention layers, improving
/// both panoptic and instance segmentation quality.
/// </para>
/// <para>
/// <b>Reference:</b> Wang et al., "Mixed-Query Transformer: A Unified Image Segmentation Architecture", arXiv:2404.04469, 2024.
/// </para>
/// </remarks>
public enum MixedQueryTransformerModelSize
{
    /// <summary>
    /// ResNet-50 backbone. Efficient baseline variant.
    /// </summary>
    R50,

    /// <summary>
    /// Swin-L backbone. High-accuracy variant with Swin Transformer.
    /// </summary>
    SwinLarge,

    /// <summary>
    /// Swin-B backbone, the paper's default image encoder (Wang et al. 2024, Sec. 4.1).
    /// </summary>
    SwinBase
}
