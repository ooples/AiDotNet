using AiDotNet.Models.Options;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>PointLLM's two training stages (Xu et al. 2024, section 3.3).</summary>
public enum PointLLMTrainingStage
{
    /// <summary>Feature alignment: only the projector and the embeddings of <c>&lt;p_start&gt;</c> and <c>&lt;p_end&gt;</c> train.</summary>
    FeatureAlignment,

    /// <summary>Instruction tuning: the projector and the language model train.</summary>
    InstructionTuning,
}

/// <summary>
/// Configuration options for PointLLM (Xu et al. 2024), which answers questions about a coloured point cloud.
/// </summary>
/// <remarks>
/// <para>The defaults are the paper's 7B model: 8192 points of position and colour, Point-BERT with 513 output tokens of width
/// 384, a projector with hidden widths 1024 and 2048, and Vicuna-7B.</para>
/// <para>PointLLM reads Vicuna's SentencePiece model (<c>tokenizer.model</c>), which is not shipped: set
/// <see cref="TokenizerPath"/> or <see cref="TokenizerModel"/>.</para>
/// <para><b>For Beginners:</b> These options set the sizes of the part that reads the points and of the part that writes the
/// answer. For the paper's model you only need to supply the tokenizer.</para>
/// </remarks>
[AiDotNet.Attributes.DimensionDivisibility(nameof(PointEncoderDim), nameof(PointEncoderHeads))]
[AiDotNet.Attributes.DimensionDivisibility(nameof(LlmHidden), nameof(LlmHeads))]
[AiDotNet.Attributes.DimensionDivisibility(nameof(LlmHeads), nameof(LlmKeyValueHeads))]
public class PointLLMOptions : ModelOptions
{
    /// <summary>Initializes a new instance with the paper's 7B configuration.</summary>
    public PointLLMOptions()
    {
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public PointLLMOptions(PointLLMOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        TokenizerPath = other.TokenizerPath;
        TokenizerModel = other.TokenizerModel is null ? null : (byte[])other.TokenizerModel.Clone();
        TokenizerPieces = other.TokenizerPieces;
        TrainingStage = other.TrainingStage;
        MaxPoints = other.MaxPoints;
        PointChannels = other.PointChannels;
        PointGroups = other.PointGroups;
        PointGroupSize = other.PointGroupSize;
        PointGroupDim = other.PointGroupDim;
        PointEncoderDim = other.PointEncoderDim;
        PointEncoderLayers = other.PointEncoderLayers;
        PointEncoderHeads = other.PointEncoderHeads;
        ProjectorHiddenDims = (int[])other.ProjectorHiddenDims.Clone();
        LlmHidden = other.LlmHidden;
        LlmLayers = other.LlmLayers;
        LlmHeads = other.LlmHeads;
        LlmKeyValueHeads = other.LlmKeyValueHeads;
        LlmIntermediate = other.LlmIntermediate;
        MaxSequenceLength = other.MaxSequenceLength;
        MaxGenerationLength = other.MaxGenerationLength;
    }

    /// <summary>Gets or sets the path of Vicuna's SentencePiece <c>tokenizer.model</c>.</summary>
    public string? TokenizerPath { get; set; }

    /// <summary>Gets or sets the bytes of a SentencePiece BPE model, in place of <see cref="TokenizerPath"/>.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Serialized SentencePiece BPE weights are an opaque model asset, not scalar configuration. Arbitrary byte-array perturbations corrupt protobuf; GlammTokenizerReferenceTests compares valid model bytes, tokenization and decoding to the pinned reference.")]
    public byte[]? TokenizerModel { get; set; }

    /// <summary>Gets or sets the pieces of the tokenizer the language model embeds (32000, Vicuna's), used to size the
    /// network when it is built before its tokenizer is supplied; a tokenizer loaded later must have this many.</summary>
    public int TokenizerPieces { get; set; } = 32000;

    /// <summary>Gets or sets which of the paper's two stages training runs, which decides the parts that learn and the
    /// learning rate (2e-3, then 2e-5). PointLLM fixes the optimizer and trainable layers at construction.
    /// For a different stage, create a new model with the desired stage and transfer the learned weights.</summary>
    public PointLLMTrainingStage TrainingStage { get; set; } = PointLLMTrainingStage.InstructionTuning;

    /// <summary>Gets or sets the most points read (8192); a larger cloud is reduced to this many spread-out points.</summary>
    [AiDotNet.Attributes.PaperDefault(8192, Source = "Xu et al. 2024, section 5.1, Implementation details, points per cloud (n).")]
    public int MaxPoints { get; set; } = 8192;

    /// <summary>Gets or sets the values per point (6: x, y, z, then red, green and blue in 0..1).</summary>
    [AiDotNet.Attributes.PaperDefault(6, Source = "Xu et al. 2024, section 5.1, Implementation details, input dimensions per point (d).")]
    public int PointChannels { get; set; } = 6;

    /// <summary>Gets or sets the groups the cloud is divided into, one token each (512).</summary>
    public int PointGroups { get; set; } = 512;

    /// <summary>Gets or sets the points per group (32).</summary>
    public int PointGroupSize { get; set; } = 32;

    /// <summary>Gets or sets the width of the group embedding (256).</summary>
    public int PointGroupDim { get; set; } = 256;

    /// <summary>Gets or sets the point encoder's width (384).</summary>
    [AiDotNet.Attributes.PaperDefault(384, Source = "Xu et al. 2024, section 5.1, Implementation details, point feature width (c).")]
    public int PointEncoderDim { get; set; } = 384;

    /// <summary>Gets or sets the point encoder's layers (12).</summary>
    public int PointEncoderLayers { get; set; } = 12;

    /// <summary>Gets or sets the point encoder's attention heads (6).</summary>
    public int PointEncoderHeads { get; set; } = 6;

    /// <summary>Gets or sets the projector's hidden widths (1024 and 2048); its last layer ends at <see cref="LlmHidden"/>.</summary>
    public int[] ProjectorHiddenDims { get; set; } = { 1024, 2048 };

    /// <summary>Gets or sets the language model's width (4096; 5120 for the 13B model).</summary>
    public int LlmHidden { get; set; } = 4096;

    /// <summary>Gets or sets the language model's layers (32; 40 for the 13B model).</summary>
    public int LlmLayers { get; set; } = 32;

    /// <summary>Gets or sets the language model's attention heads (32; 40 for the 13B model).</summary>
    public int LlmHeads { get; set; } = 32;

    /// <summary>Gets or sets the language model's key-value heads (32; 40 for the 13B model).</summary>
    public int LlmKeyValueHeads { get; set; } = 32;

    /// <summary>Gets or sets the language model's SwiGLU width (11008; 13824 for the 13B model).</summary>
    public int LlmIntermediate { get; set; } = 11008;

    /// <summary>Gets or sets the longest sequence of text and point tokens (2048, LLaMA's context); a longer training
    /// conversation is cut there.</summary>
    public int MaxSequenceLength { get; set; } = 2048;

    /// <summary>Gets or sets the most tokens an answer may have when the call does not say (512).</summary>
    public int MaxGenerationLength { get; set; } = 512;
}
