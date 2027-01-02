using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Referring;

/// <summary>
/// Configuration options for PixelLM pixel-level reasoning segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the PixelLM model. Default values follow the original paper settings.</para>
/// </remarks>
public class PixelLMOptions : ReferringSegmentationOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public PixelLMOptions()
    {
        NumClasses = 1;
        DropRate = 0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public PixelLMOptions(PixelLMOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        CopyReferringSettings(other);

        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
        TokenizerPath = other.TokenizerPath;
        TokenizerModel = other.TokenizerModel is null ? null : (byte[])other.TokenizerModel.Clone();
        ClipImageSize = other.ClipImageSize;
        ClipPatchSize = other.ClipPatchSize;
        ClipHidden = other.ClipHidden;
        ClipLayers = other.ClipLayers;
        ClipHeads = other.ClipHeads;
        ClipIntermediate = other.ClipIntermediate;
        LlmVocabSize = other.LlmVocabSize;
        LlmHidden = other.LlmHidden;
        LlmLayers = other.LlmLayers;
        LlmHeads = other.LlmHeads;
        LlmIntermediate = other.LlmIntermediate;
        LoraRank = other.LoraRank;
        LoraAlpha = other.LoraAlpha;
        LoraDropout = other.LoraDropout;
        SegTokensPerScale = other.SegTokensPerScale;
        FeatureScales = other.FeatureScales;
        PromptDimension = other.PromptDimension;
        MaskDecoderDepth = other.MaskDecoderDepth;
        MaskDecoderMlpDimension = other.MaskDecoderMlpDimension;
        MaskDecoderHeads = other.MaskDecoderHeads;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        OptimizerBatchSize = other.OptimizerBatchSize;
        OptimizerBeta1 = other.OptimizerBeta1;
        OptimizerBeta2 = other.OptimizerBeta2;
        OptimizerEpsilon = other.OptimizerEpsilon;
    }

    /// <summary>Gets or sets the AdamW learning rate. The paper default is 3e-4.</summary>
    public double LearningRate { get; set; } = 3e-4;

    /// <summary>Gets or sets decoupled weight decay. The paper default is zero.</summary>
    public double WeightDecay { get; set; } = 0.0;

    /// <summary>Gets or sets the optimizer batch size. The paper default is 16.</summary>
    public int OptimizerBatchSize { get; set; } = 16;

    /// <summary>Gets or sets AdamW's first-moment decay.</summary>
    public double OptimizerBeta1 { get; set; } = 0.9;

    /// <summary>Gets or sets AdamW's second-moment decay. The paper default is 0.95.</summary>
    public double OptimizerBeta2 { get; set; } = 0.95;

    /// <summary>Gets or sets AdamW's numerical-stability epsilon.</summary>
    public double OptimizerEpsilon { get; set; } = 1e-8;




    /// <summary>Gets or sets the path of LLaVA's Vicuna SentencePiece <c>tokenizer.model</c>. Without a tokenizer the text is encoded with LLaMA's byte pieces (<c>&lt;0x00&gt;</c> to <c>&lt;0xFF&gt;</c>, ids 3-258).</summary>
    public string? TokenizerPath { get; set; }

    /// <summary>Gets or sets the bytes of the Vicuna SentencePiece model (an alternative to <see cref="TokenizerPath"/>).</summary>
    public byte[]? TokenizerModel { get; set; }

    /// <summary>Gets or sets the CLIP tower's input side. Default: 448 (PixelLM resizes the ViT-L/14-336 positions to 448, a 32x32 patch grid).</summary>
    public int ClipImageSize { get; set; } = 448;

    /// <summary>Gets or sets the CLIP patch side. Default: 14 (ViT-L/14).</summary>
    public int ClipPatchSize { get; set; } = 14;

    /// <summary>Gets or sets the CLIP width. Default: 1024 (ViT-L).</summary>
    public int ClipHidden { get; set; } = 1024;

    /// <summary>Gets or sets the CLIP depth. Default: 24 (ViT-L). The decoder reads hidden states -2 and -11.</summary>
    public int ClipLayers { get; set; } = 24;

    /// <summary>Gets or sets the CLIP attention heads. Default: 16.</summary>
    public int ClipHeads { get; set; } = 16;

    /// <summary>Gets or sets the CLIP MLP width. Default: 4096.</summary>
    public int ClipIntermediate { get; set; } = 4096;

    /// <summary>Gets or sets the LLM vocabulary, including the segmentation codebook tokens (the last ids). Default: 32009 (PixelLM-7B).</summary>
    public int LlmVocabSize { get; set; } = 32009;

    /// <summary>Gets or sets the LLM width. Default: 4096 (LLaVA-7B; 5120 for PixelLM-13B).</summary>
    public int LlmHidden { get; set; } = 4096;

    /// <summary>Gets or sets the LLM depth. Default: 32 (40 for 13B).</summary>
    public int LlmLayers { get; set; } = 32;

    /// <summary>Gets or sets the LLM attention heads. Default: 32 (40 for 13B).</summary>
    public int LlmHeads { get; set; } = 32;

    /// <summary>Gets or sets the LLM MLP width. Default: 11008 (13824 for 13B).</summary>
    public int LlmIntermediate { get; set; } = 11008;

    /// <summary>Gets or sets the LoRA rank on q_proj and v_proj (0 trains the whole LLM). Default: 8.</summary>
    public int LoraRank { get; set; } = 8;

    /// <summary>Gets or sets the LoRA alpha. Default: 16.</summary>
    public double LoraAlpha { get; set; } = 16;

    /// <summary>Gets or sets the LoRA dropout. Default: 0.05.</summary>
    public double LoraDropout { get; set; } = 0.05;

    /// <summary>Gets or sets the codebook tokens per scale (<c>seg_token_num</c>). Default: 3.</summary>
    public int SegTokensPerScale { get; set; } = 3;

    /// <summary>Gets or sets the decoder scales (<c>image_feature_scale_num</c>): CLIP hidden states -2 and -11. Default: 2.</summary>
    public int FeatureScales { get; set; } = 2;

    /// <summary>Gets or sets the pixel decoder's width. Default: 256.</summary>
    public int PromptDimension { get; set; } = 256;

    /// <summary>Gets or sets the depth of each scale's two-way transformer. Default: 2.</summary>
    public int MaskDecoderDepth { get; set; } = 2;

    /// <summary>Gets or sets the two-way transformer MLP width. Default: 2048.</summary>
    public int MaskDecoderMlpDimension { get; set; } = 2048;

    /// <summary>Gets or sets the two-way transformer heads. Default: 8.</summary>
    public int MaskDecoderHeads { get; set; } = 8;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1), or when a network size is invalid.
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        ValidateTextQuerySettings();
        ValidateMaskThreshold();
        if (ClipImageSize <= 0 || ClipPatchSize <= 0 || ClipImageSize % ClipPatchSize != 0)
            throw new ArgumentException("The CLIP side must be a positive multiple of its patch.", nameof(ClipImageSize));
        if (ClipHidden <= 0 || ClipHeads <= 0 || ClipHidden % ClipHeads != 0 || ClipIntermediate <= 0 || ClipLayers < 1)
            throw new ArgumentException("The CLIP width must divide by its heads, with a positive depth and MLP width.", nameof(ClipHidden));
        if (LlmHidden <= 0 || LlmHeads <= 0 || LlmHidden % LlmHeads != 0 || LlmIntermediate <= 0 || LlmLayers < 1)
            throw new ArgumentException("The LLM width must divide by its heads, with a positive depth and MLP width.", nameof(LlmHidden));
        if (!AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(LoraAlpha))
            throw new ArgumentException("The LoRA alpha must be finite.", nameof(LoraAlpha));
        if (!AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(LoraDropout) || LoraDropout < 0 || LoraDropout >= 1)
            throw new ArgumentException("The LoRA dropout must be a finite fraction in [0, 1).", nameof(LoraDropout));
        if (LoraRank < 0)
            throw new ArgumentException("The LoRA rank cannot be negative.", nameof(LoraRank));
        if (SegTokensPerScale < 1)
            throw new ArgumentException("PixelLM needs at least one codebook token per scale.", nameof(SegTokensPerScale));
        if (FeatureScales < 1 || FeatureScales > PixelLMConfiguration.ScaleLayers.Length)
            throw new ArgumentException($"PixelLM reads one or {PixelLMConfiguration.ScaleLayers.Length} CLIP scales.", nameof(FeatureScales));
        if (ClipLayers + 1 < -PixelLMConfiguration.ScaleLayers[FeatureScales - 1])
            throw new ArgumentException("The CLIP tower is too shallow for the hidden states the scales read.", nameof(ClipLayers));
        if (LlmVocabSize < 259 + SegTokensPerScale * FeatureScales)
            throw new ArgumentException("The vocabulary must hold LLaMA's specials, its 256 byte pieces and the codebook.", nameof(LlmVocabSize));
        if (MaskDecoderHeads <= 0 || PromptDimension < 8 || PromptDimension % 8 != 0 || PromptDimension % MaskDecoderHeads != 0)
            throw new ArgumentException("The pixel decoder's width must be a positive multiple of 8 that divides by its heads.", nameof(PromptDimension));
        if (MaskDecoderDepth < 1 || MaskDecoderMlpDimension <= 0)
            throw new ArgumentException("The pixel decoder needs a positive depth and MLP width.", nameof(MaskDecoderDepth));
    }
}
