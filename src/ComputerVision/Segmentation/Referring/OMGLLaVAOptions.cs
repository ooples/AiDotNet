using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Referring;

/// <summary>
/// Configuration options for OMG-LLaVA unified pixel-level reasoning.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the OMGLLaVA model. Default values are the paper's 7B configuration: OMG-Seg on the CLIP ConvNeXt-L at 1024x1024, InternLM2-chat-7B with LoRA r 512, and OMG-LLaVA's projectors.</para>
/// </remarks>
public class OMGLLaVAOptions : ReferringSegmentationOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public OMGLLaVAOptions()
    {
        NumClasses = 1;
        DropRate = 0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public OMGLLaVAOptions(OMGLLaVAOptions other)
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
        ImageSize = other.ImageSize;
        PerceptionClassNames = other.PerceptionClassNames?.ToArray();
        SegBackboneWidth = other.SegBackboneWidth;
        SegBackboneDepths = (int[])other.SegBackboneDepths.Clone();
        SegHiddenDimension = other.SegHiddenDimension;
        SegQueries = other.SegQueries;
        SegDecoderLayers = other.SegDecoderLayers;
        SegFeedForwardDimension = other.SegFeedForwardDimension;
        SegPixelDecoderLayers = other.SegPixelDecoderLayers;
        SegPixelDecoderFeedForwardDimension = other.SegPixelDecoderFeedForwardDimension;
        PerceptionClasses = other.PerceptionClasses;
        LlmVocabSize = other.LlmVocabSize;
        LlmHidden = other.LlmHidden;
        LlmLayers = other.LlmLayers;
        LlmHeads = other.LlmHeads;
        LlmKeyValueHeads = other.LlmKeyValueHeads;
        LlmIntermediate = other.LlmIntermediate;
        LlmRopeTheta = other.LlmRopeTheta;
        LoraRank = other.LoraRank;
        LoraAlpha = other.LoraAlpha;
        LoraDropout = other.LoraDropout;
        TokenizerPath = other.TokenizerPath;
        TokenizerModel = other.TokenizerModel is null ? null : (byte[])other.TokenizerModel.Clone();
    }

    /// <summary>The side OMG-LLaVA reads images at (1024x1024).</summary>
    public int ImageSize { get; set; } = 1024;

    /// <summary>The CLIP ConvNeXt's first-stage width (ConvNeXt-L: 192).</summary>
    public int SegBackboneWidth { get; set; } = 192;

    /// <summary>The CLIP ConvNeXt's stage depths (ConvNeXt-L: 3-3-27-3).</summary>
    public int[] SegBackboneDepths { get; set; } = [3, 3, 27, 3];

    /// <summary>OMG-Seg's pixel and transformer decoder width (256).</summary>
    public int SegHiddenDimension { get; set; } = 256;

    /// <summary>OMG-Seg's object queries (300).</summary>
    public int SegQueries { get; set; } = 300;

    /// <summary>OMG-Seg's masked-attention decoder layers (9).</summary>
    public int SegDecoderLayers { get; set; } = 9;

    /// <summary>OMG-Seg's decoder FFN width (2048).</summary>
    public int SegFeedForwardDimension { get; set; } = 2048;

    /// <summary>OMG-Seg's deformable pixel-decoder layers (6).</summary>
    public int SegPixelDecoderLayers { get; set; } = 6;

    /// <summary>OMG-Seg's pixel-decoder FFN width (1024).</summary>
    public int SegPixelDecoderFeedForwardDimension { get; set; } = 1024;

    /// <summary>The classes of OMG-Seg's perception classifier (COCO panoptic: 133).</summary>
    public int PerceptionClasses { get; set; } = 133;

    /// <summary>Gets or sets the names of the perception classes the text encoder embeds for OMG-Seg's classifier (one
    /// per <see cref="PerceptionClasses"/>; COCO panoptic in the paper), or null for "class 0" to "class N-1".</summary>
    public string[]? PerceptionClassNames { get; set; }

    /// <summary>The LLM vocabulary: InternLM2's 92,544 tokens plus [SEG], &lt;p&gt;, &lt;/p&gt; and &lt;region&gt;; the last four ids are these, preceded by &lt;|im_start|&gt; and &lt;|im_end|&gt;.</summary>
    public int LlmVocabSize { get; set; } = 92548;

    /// <summary>The LLM width (InternLM2-7B: 4096).</summary>
    public int LlmHidden { get; set; } = 4096;

    /// <summary>The LLM depth (InternLM2-7B: 32).</summary>
    public int LlmLayers { get; set; } = 32;

    /// <summary>The LLM attention heads (InternLM2-7B: 32).</summary>
    public int LlmHeads { get; set; } = 32;

    /// <summary>The LLM key-value heads (InternLM2-7B: 8, grouped-query attention).</summary>
    public int LlmKeyValueHeads { get; set; } = 8;

    /// <summary>The LLM feed-forward width (InternLM2-7B: 14336).</summary>
    public int LlmIntermediate { get; set; } = 14336;

    /// <summary>The LLM's rotary base (InternLM2: 1e6).</summary>
    public double LlmRopeTheta { get; set; } = 1000000;

    /// <summary>The LoRA rank on every LLM projection (512).</summary>
    public int LoraRank { get; set; } = 512;

    /// <summary>The LoRA alpha (256).</summary>
    public double LoraAlpha { get; set; } = 256;

    /// <summary>The LoRA dropout (0.05).</summary>
    public double LoraDropout { get; set; } = 0.05;

    /// <summary>InternLM2's SentencePiece model file; without it prompts are tokenized as byte pieces.</summary>
    public string? TokenizerPath { get; set; } = null;

    /// <summary>InternLM2's SentencePiece model bytes, an alternative to TokenizerPath.</summary>
    public byte[]? TokenizerModel { get; set; } = null;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1), when
    /// <see cref="SegBackboneDepths"/> is not four positive stage depths, when a size, width or depth is not positive, or
    /// when <see cref="LlmRopeTheta"/>, <see cref="LoraRank"/>, <see cref="LoraAlpha"/> or <see cref="LoraDropout"/> is out
    /// of range.
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        ValidateTextQuerySettings();
        ValidateMaskThreshold();
        if (SegBackboneDepths is null || SegBackboneDepths.Length != 4 || SegBackboneDepths.Any(depth => depth <= 0))
            throw new ArgumentException("Specify exactly four positive backbone stage depths.", nameof(SegBackboneDepths));
        if (ImageSize <= 0 || SegBackboneWidth <= 0 || SegHiddenDimension <= 0 || SegQueries <= 0 || SegDecoderLayers <= 0
            || SegFeedForwardDimension <= 0 || SegPixelDecoderLayers <= 0 || SegPixelDecoderFeedForwardDimension <= 0
            || PerceptionClasses <= 0 || LlmVocabSize <= 0 || LlmHidden <= 0 || LlmLayers <= 0 || LlmHeads <= 0
            || LlmKeyValueHeads <= 0 || LlmIntermediate <= 0)
            throw new ArgumentException("Every OMG-LLaVA size, width, depth and head count must be positive.");
        if (!AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(LlmRopeTheta) || LlmRopeTheta <= 0)
            throw new ArgumentException("The LLM's rotary base must be finite and positive.", nameof(LlmRopeTheta));
        if (LoraRank < 0)
            throw new ArgumentException("The LoRA rank cannot be negative.", nameof(LoraRank));
        if (!AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(LoraAlpha))
            throw new ArgumentException("The LoRA alpha must be finite.", nameof(LoraAlpha));
        if (!AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(LoraDropout) || LoraDropout < 0 || LoraDropout >= 1)
            throw new ArgumentException("The LoRA dropout must be a finite fraction in [0, 1).", nameof(LoraDropout));
    }
}
