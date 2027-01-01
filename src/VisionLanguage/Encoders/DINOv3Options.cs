namespace AiDotNet.VisionLanguage.Encoders;

/// <summary>
/// Configuration options for DINOv3, the next evolution of self-supervised vision encoders.
/// </summary>
/// <remarks>
/// <para>DINOv3 (Meta, 2025) scales self-supervised ViT to 7B parameters trained on 1.7B images,
/// outperforming SigLIP 2 on most vision benchmarks. It introduces improved training recipes
/// with enhanced data augmentation and longer training schedules.</para>
/// </remarks>
public class DINOv3Options : VisionEncoderOptions
{
    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public DINOv3Options(DINOv3Options other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        ImageSize = other.ImageSize;
        EmbeddingDim = other.EmbeddingDim;
        PatchSize = other.PatchSize;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        FfnMultiplier = other.FfnMultiplier;
        DropoutRate = other.DropoutRate;
        ImageMean = other.ImageMean;
        ImageStd = other.ImageStd;
        ModelPath = other.ModelPath;
        OnnxOptions = other.OnnxOptions;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        NumRegisterTokens = other.NumRegisterTokens;
        UseRegisterTokens = other.UseRegisterTokens;
        DINOHeadDim = other.DINOHeadDim;
        IBOTMaskRatio = other.IBOTMaskRatio;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        UseSwiGLU = other.UseSwiGLU;
    }

    /// <summary>
    /// Gets or sets the number of register tokens.
    /// </summary>
    public int NumRegisterTokens { get; set; } = 8;

    /// <summary>
    /// Gets or sets whether to use register tokens.
    /// </summary>
    public bool UseRegisterTokens { get; set; } = true;

    /// <summary>
    /// Gets or sets the number of prototypes of the DINO head, the width of the distribution the student matches to
    /// the teacher's for each image. The iBOT head gets 98,304 / 262,144 of it.
    /// </summary>
    /// <remarks>262,144 (<c>dino.head_n_prototypes</c> of the official <c>dinov3_vit7b16_pretrain.yaml</c>, with
    /// <c>ibot.head_n_prototypes</c> 98,304).</remarks>
    public int DINOHeadDim { get; set; } = 262144;

    /// <summary>
    /// Gets or sets the largest iBOT mask ratio: half of the images in a step are masked, at ratios spread evenly
    /// from 0.1 to this value.
    /// </summary>
    /// <remarks>0.5 (<c>ibot.mask_ratio_min_max: [0.1, 0.5]</c>, <c>mask_sample_probability: 0.5</c> in the official
    /// DINOv3 configurations).</remarks>
    public double IBOTMaskRatio { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets whether to use SwiGLU activation in the FFN.
    /// </summary>
    public bool UseSwiGLU { get; set; } = true;

    /// <summary>Initializes a new instance with default values.</summary>
    public DINOv3Options()
    {
        ImageSize = 518;
        EmbeddingDim = 1536;
        PatchSize = 14;
        NumLayers = 40;
        NumHeads = 24;
        ImageMean = [0.485, 0.456, 0.406];
        ImageStd = [0.229, 0.224, 0.225];
        // The teacher is the exponential moving average of the student, and it is the model DINOv3 releases and
        // evaluates: an EMA factor of 0.999 (Simeoni et al. 2025, Sec. 4; schedules.momentum 0.999 in
        // dinov3_vit7b16_gram_anchor.yaml).
        EmaDecay = 0.999;
        EvalWithEmaWeights = true;
    }
}
