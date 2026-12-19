namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// Widths and depths of a query-based mask transformer (Mask2Former / Mask DINO family): the deformable-attention
/// pixel decoder and the query decoder. Mask DINO, MQ-Former, UNINEXT and UniVS each default it to their paper's
/// configuration.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> These models first refine the backbone's multi-scale features with a "pixel decoder", then
/// let a fixed set of learned or selected "queries" each find one object or region and predict its class and mask.
/// The defaults are the papers' sizes; smaller values make a lighter model.
/// </para>
/// </remarks>
public class MaskTransformerArchitectureOptions
{
    /// <summary>Initializes the options with Mask2Former's defaults (256 wide, 6 pixel-decoder layers, 9 decoder layers).</summary>
    public MaskTransformerArchitectureOptions()
    {
    }

    /// <summary>Copies <paramref name="other"/>.</summary>
    public MaskTransformerArchitectureOptions(MaskTransformerArchitectureOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        HiddenDimension = other.HiddenDimension;
        MaskDimension = other.MaskDimension;
        DecoderFeedForwardDimension = other.DecoderFeedForwardDimension;
        PixelDecoderFeedForwardDimension = other.PixelDecoderFeedForwardDimension;
        PixelDecoderLayers = other.PixelDecoderLayers;
        DecoderLayers = other.DecoderLayers;
        NumHeads = other.NumHeads;
        NumSamplingPoints = other.NumSamplingPoints;
        ExtraFeatureLevels = other.ExtraFeatureLevels;
        BackboneChannels = other.BackboneChannels?.ToArray();
        BackboneDepths = other.BackboneDepths?.ToArray();
    }

    /// <summary>Width of the pixel decoder and the queries (<c>CONVS_DIM</c> / <c>HIDDEN_DIM</c>, 256). Must be a multiple of 32 (GroupNorm groups).</summary>
    public int HiddenDimension { get; set; } = 256;

    /// <summary>Width of the per-pixel mask features and the mask embedding (<c>MASK_DIM</c>, 256).</summary>
    public int MaskDimension { get; set; } = 256;

    /// <summary>FFN hidden width of the query decoder layers (<c>DIM_FEEDFORWARD</c>, 2048).</summary>
    public int DecoderFeedForwardDimension { get; set; } = 2048;

    /// <summary>FFN hidden width of the deformable pixel-decoder layers (1024 in Mask2Former, 2048 in Mask DINO).</summary>
    public int PixelDecoderFeedForwardDimension { get; set; } = 1024;

    /// <summary>Deformable encoder layers of the pixel decoder (<c>TRANSFORMER_ENC_LAYERS</c>, 6).</summary>
    public int PixelDecoderLayers { get; set; } = 6;

    /// <summary>Query decoder layers (9).</summary>
    public int DecoderLayers { get; set; } = 9;

    /// <summary>Attention heads in the pixel decoder and the query decoder (8).</summary>
    public int NumHeads { get; set; } = 8;

    /// <summary>Deformable-attention sampling points per head and level (4).</summary>
    public int NumSamplingPoints { get; set; } = 4;

    /// <summary>Extra feature levels below stride 32 made by stride-2 convolutions (0 in Mask2Former, 1 in Mask DINO).</summary>
    public int ExtraFeatureLevels { get; set; }

    /// <summary>Backbone stage widths (<c>res2..res5</c>); null uses the model size's backbone.</summary>
    public int[]? BackboneChannels { get; set; }

    /// <summary>Backbone stage depths; null uses the model size's backbone.</summary>
    public int[]? BackboneDepths { get; set; }

    internal DeformablePixelDecoderShape PixelDecoderShape()
        => new(HiddenDimension, MaskDimension, PixelDecoderFeedForwardDimension, PixelDecoderLayers, NumHeads,
            NumSamplingPoints, ExtraFeatureLevels);

    /// <summary>The backbone: the model size's, with any width or depth overrides applied.</summary>
    internal QueryBackboneShape BackboneShape(QueryBackboneShape modelSizeBackbone)
    {
        if (BackboneChannels is null && BackboneDepths is null) return modelSizeBackbone;
        return new QueryBackboneShape(modelSizeBackbone.Kind, BackboneChannels ?? modelSizeBackbone.Channels,
            BackboneDepths ?? modelSizeBackbone.Depths, modelSizeBackbone.Kind == QueryBackboneKind.Swin ? modelSizeBackbone.Heads : null,
            modelSizeBackbone.WindowSize, modelSizeBackbone.DropPathRate, modelSizeBackbone.InputHeight, modelSizeBackbone.InputWidth);
    }
}
