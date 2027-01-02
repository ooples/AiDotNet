using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Referring;

/// <summary>
/// Configuration options for LISA reasoning segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the LISA model. The defaults are the released LISA-7B-v1
/// (dvlab-research/LISA, <c>xinlai/LISA-7B-v1</c>): CLIP ViT-L/14 at 224, LLaVA-Lightning-7B-v1-1 (LLaMA-7B) with LoRA,
/// and SAM ViT-H.</para>
/// </remarks>
public class LISAOptions : ReferringSegmentationOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public LISAOptions()
    {
        NumClasses = 1;
        DropRate = 0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public LISAOptions(LISAOptions other)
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
        LlmRmsEpsilon = other.LlmRmsEpsilon;
        LoraRank = other.LoraRank;
        LoraAlpha = other.LoraAlpha;
        LoraDropout = other.LoraDropout;
        SamImageSize = other.SamImageSize;
        SamEncoderDim = other.SamEncoderDim;
        SamEncoderDepth = other.SamEncoderDepth;
        SamEncoderHeads = other.SamEncoderHeads;
        SamGlobalAttentionBlocks = (int[])other.SamGlobalAttentionBlocks.Clone();
        SamPromptDimension = other.SamPromptDimension;
        SamDecoderMlpDimension = other.SamDecoderMlpDimension;
    }

    /// <summary>Gets or sets the path of the LLM's SentencePiece <c>tokenizer.model</c>. Without a tokenizer the text is encoded with LLaMA's byte pieces (<c>&lt;0x00&gt;</c> to <c>&lt;0xFF&gt;</c>, ids 3-258).</summary>
    public string? TokenizerPath { get; set; }

    /// <summary>Gets or sets the bytes of the SentencePiece model (an alternative to <see cref="TokenizerPath"/>).</summary>
    public byte[]? TokenizerModel { get; set; }

    /// <summary>Gets or sets the CLIP tower's input side. Default: 224 (<c>openai/clip-vit-large-patch14</c>).</summary>
    public int ClipImageSize { get; set; } = 224;

    /// <summary>Gets or sets the CLIP patch side. Default: 14 (ViT-L/14).</summary>
    public int ClipPatchSize { get; set; } = 14;

    /// <summary>Gets or sets the CLIP width. Default: 1024 (ViT-L).</summary>
    public int ClipHidden { get; set; } = 1024;

    /// <summary>Gets or sets the CLIP depth. Default: 24 (ViT-L); LLaVA reads hidden state -2.</summary>
    public int ClipLayers { get; set; } = 24;

    /// <summary>Gets or sets the CLIP attention heads. Default: 16.</summary>
    public int ClipHeads { get; set; } = 16;

    /// <summary>Gets or sets the CLIP MLP width. Default: 4096.</summary>
    public int ClipIntermediate { get; set; } = 4096;

    /// <summary>Gets or sets the LLM vocabulary; its last id is <c>[SEG]</c>. Default: 32004 (LLaMA's 32,000, <c>&lt;im_patch&gt;</c>, <c>&lt;im_start&gt;</c>, <c>&lt;im_end&gt;</c> and <c>[SEG]</c>).</summary>
    public int LlmVocabSize { get; set; } = 32004;

    /// <summary>Gets or sets the LLM width. Default: 4096 (LLaMA-7B; 5120 for LISA-13B).</summary>
    public int LlmHidden { get; set; } = 4096;

    /// <summary>Gets or sets the LLM depth. Default: 32 (40 for 13B).</summary>
    public int LlmLayers { get; set; } = 32;

    /// <summary>Gets or sets the LLM attention heads. Default: 32 (40 for 13B).</summary>
    public int LlmHeads { get; set; } = 32;

    /// <summary>Gets or sets the LLM MLP width. Default: 11008 (13824 for 13B).</summary>
    public int LlmIntermediate { get; set; } = 11008;

    /// <summary>Gets or sets the LLM's RMSNorm epsilon. Default: 1e-6 (<c>rms_norm_eps</c> of LISA-7B-v1).</summary>
    public double LlmRmsEpsilon { get; set; } = 1e-6;

    /// <summary>Gets or sets the LoRA rank on the attention projections (0 trains the whole LLM). Default: 8.</summary>
    public int LoraRank { get; set; } = 8;

    /// <summary>Gets or sets the LoRA alpha. Default: 16.</summary>
    public double LoraAlpha { get; set; } = 16;

    /// <summary>Gets or sets the LoRA dropout. Default: 0.05.</summary>
    public double LoraDropout { get; set; } = 0.05;

    /// <summary>Gets or sets SAM's encoder side (images are resized so their longer side is this). Default: 1024.</summary>
    public int SamImageSize { get; set; } = 1024;

    /// <summary>Gets or sets SAM's ViT width. Default: 1280 (ViT-H).</summary>
    public int SamEncoderDim { get; set; } = 1280;

    /// <summary>Gets or sets SAM's ViT depth. Default: 32 (ViT-H).</summary>
    public int SamEncoderDepth { get; set; } = 32;

    /// <summary>Gets or sets SAM's ViT heads. Default: 16 (ViT-H).</summary>
    public int SamEncoderHeads { get; set; } = 16;

    /// <summary>Gets or sets the SAM ViT blocks that attend globally. Default: 7, 15, 23, 31 (ViT-H).</summary>
    public int[] SamGlobalAttentionBlocks { get; set; } = { 7, 15, 23, 31 };

    /// <summary>Gets or sets SAM's prompt width, also <c>text_hidden_fcs</c>' output (<c>out_dim</c>). Default: 256.</summary>
    public int SamPromptDimension { get; set; } = 256;

    /// <summary>Gets or sets the MLP width of SAM's two-way transformer. Default: 2048.</summary>
    public int SamDecoderMlpDimension { get; set; } = 2048;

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
        if (!AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(LlmRmsEpsilon) || LlmRmsEpsilon <= 0)
            throw new ArgumentException("The LLM's RMSNorm epsilon must be finite and positive.", nameof(LlmRmsEpsilon));
        if (LlmHidden <= 0 || LlmHeads <= 0 || LlmHidden % LlmHeads != 0 || LlmIntermediate <= 0 || LlmLayers < 1)
            throw new ArgumentException("The LLM width must divide by its heads, with a positive depth and MLP width.", nameof(LlmHidden));
        if (!AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(LoraAlpha))
            throw new ArgumentException("The LoRA alpha must be finite.", nameof(LoraAlpha));
        if (!AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(LoraDropout) || LoraDropout < 0 || LoraDropout >= 1)
            throw new ArgumentException("The LoRA dropout must be a finite fraction in [0, 1).", nameof(LoraDropout));
        if (LoraRank < 0)
            throw new ArgumentException("The LoRA rank cannot be negative.", nameof(LoraRank));
        if (SamImageSize <= 0 || SamImageSize % 16 != 0)
            throw new ArgumentException("SAM's side must be a positive multiple of its 16-pixel patch.", nameof(SamImageSize));
        if (SamEncoderDim <= 0 || SamEncoderHeads <= 0 || SamEncoderDim % SamEncoderHeads != 0 || SamEncoderDepth < 1)
            throw new ArgumentException("SAM's ViT width must divide by its heads, with a positive depth.", nameof(SamEncoderDim));
        if (SamGlobalAttentionBlocks is null || SamGlobalAttentionBlocks.Any(i => i < 0 || i >= SamEncoderDepth))
            throw new ArgumentException("SAM's global-attention blocks must be blocks of its ViT.", nameof(SamGlobalAttentionBlocks));
        if (SamPromptDimension < 16 || SamPromptDimension % 16 != 0 || SamDecoderMlpDimension <= 0)
            throw new ArgumentException("SAM's prompt width must be a positive multiple of 16 (eight heads at half width).", nameof(SamPromptDimension));
    }
}
