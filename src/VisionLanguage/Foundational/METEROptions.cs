using AiDotNet.VisionLanguage.Encoders;

namespace AiDotNet.VisionLanguage.Foundational;

/// <summary>
/// Configuration options for METER (Multimodal End-to-end TransformER).
/// </summary>
/// <remarks>
/// <para>METER (Dou et al., CVPR 2022) is a systematic study of vision-language pre-training
/// components. It uses separate CLIP ViT vision encoder and RoBERTa text encoder, connected
/// by a co-attention transformer fusion module, providing an optimized combination of
/// architecture choices for VLP.</para>
/// </remarks>
public class METEROptions : FoundationalVLMOptions
{
    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public METEROptions(METEROptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        ImageSize = other.ImageSize;
        VisionDim = other.VisionDim;
        TextDim = other.TextDim;
        FusionDim = other.FusionDim;
        NumVisionLayers = other.NumVisionLayers;
        NumTextLayers = other.NumTextLayers;
        NumFusionLayers = other.NumFusionLayers;
        NumHeads = other.NumHeads;
        MaxSequenceLength = other.MaxSequenceLength;
        VocabSize = other.VocabSize;
        DropoutRate = other.DropoutRate;
        FusionType = other.FusionType;
        VisualFeatureType = other.VisualFeatureType;
        ImageMean = other.ImageMean;
        ImageStd = other.ImageStd;
        ModelPath = other.ModelPath;
        OnnxOptions = other.OnnxOptions;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        NumCrossAttentionLayers = other.NumCrossAttentionLayers;
        VisionEncoder = other.VisionEncoder;
        TextEncoder = other.TextEncoder;
    }

    /// <summary>Gets or sets the number of co-attention fusion layers; the same setting as
    /// <see cref="FoundationalVLMOptions.NumFusionLayers"/> (6, the authors' <c>num_top_layer</c>).</summary>
    public int NumCrossAttentionLayers
    {
        get => NumFusionLayers;
        set => NumFusionLayers = value;
    }

    /// <summary>Gets or sets the vision encoder type.</summary>
    public ViTVariant VisionEncoder { get; set; } = ViTVariant.ViTB16;

    /// <summary>Gets or sets the text encoder type.</summary>
    public TextEncoderVariant TextEncoder { get; set; } = TextEncoderVariant.RoBERTa;

    /// <summary>Initializes a new instance with default values.</summary>
    public METEROptions()
    {
        FusionType = FusionType.CoAttention;
        VisualFeatureType = VisualFeatureType.PatchEmbeddings;
        VisionDim = 768;
        TextDim = 768;
        FusionDim = 768;
        // The authors' CLIP Transformer builds layers - 1 residual blocks (clip_model.py), so ViT-B/16 runs 11.
        NumVisionLayers = 11;
        NumTextLayers = 12;
        NumFusionLayers = 6;
        // CLIP's image normalization, which METER's clip transforms use (vision_transform.py).
        ImageMean = [0.48145466, 0.4578275, 0.40821073];
        ImageStd = [0.26862954, 0.26130258, 0.27577711];
    }
}
