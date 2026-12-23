using AiDotNet.Attributes;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.Tokenization.Interfaces;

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
/// <para>Set <see cref="Pretrained"/> to Vicuna and <see cref="PointEncoder"/> to a trained Point-BERT, as the paper starts.
/// Without them the model starts from random weights and still needs a <see cref="Tokenizer"/> for text.</para>
/// <para><b>For Beginners:</b> These options set the sizes of the part that reads the points and of the part that writes the
/// answer. For the paper's model, name the two published parts it is built from.</para>
/// </remarks>
[DimensionDivisibility(nameof(PointEncoderDim), nameof(PointEncoderHeads))]
[DimensionDivisibility(nameof(LlmHidden), nameof(LlmHeads))]
[DimensionDivisibility(nameof(LlmHeads), nameof(LlmKeyValueHeads))]
public class PointLLMOptions : ModelOptions
{
    private const string Implementation = "Xu et al. 2024, section 5.1, implementation details";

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
        Pretrained = other.Pretrained;
        PointEncoder = other.PointEncoder;
        Tokenizer = other.Tokenizer;
        VocabSize = other.VocabSize;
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
        RmsNormEpsilon = other.RmsNormEpsilon;
        MaxSequenceLength = other.MaxSequenceLength;
        MaxGenerationLength = other.MaxGenerationLength;
    }

    /// <summary>
    /// Gets or sets the language model to start with, in Hugging Face's format: <c>PretrainedSource.HuggingFace("lmsys/vicuna-7b-v1.1")</c>
    /// is the paper's, or a local copy. It gives the tokenizer too. Vicuna v1.1 has a licence of its own, which does not allow
    /// commercial use. Default: null, random weights.
    /// </summary>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>Gets or sets where a trained Point-BERT is, by the names of its official code and with
    /// <see cref="PointChannels"/> values per point: a folder or repository with <c>point_encoder_pointbert_wcolor.pth</c>,
    /// <c>model.safetensors</c> or <c>pytorch_model.bin</c>. The encoder never trains here, so without it the point tokens say little
    /// about the cloud. Default: null, random weights.</summary>
    public PretrainedSource? PointEncoder { get; set; }

    /// <summary>
    /// Gets or sets Vicuna's tokenizer, used instead of the one of <see cref="Pretrained"/>, such as
    /// <c>AutoTokenizer.FromPretrained(directory)</c> for a directory with its <c>tokenizer.model</c>. Default: null.
    /// </summary>
    /// <remarks>PointLLM adds its three tokens itself. A saved model contains the tokenizer.</remarks>
    public ITokenizer? Tokenizer { get; set; }

    /// <summary>Gets or sets the tokens the language model embeds (32003): the tokenizer's, then padding,
    /// <c>&lt;p_start&gt;</c> and <c>&lt;p_end&gt;</c>.</summary>
    [PaperDefault(32003, Source = Implementation + ": the vocabulary size of PointLLM is V = 32003")]
    public int VocabSize { get; set; } = 32003;

    /// <summary>Gets or sets which of the paper's two stages training runs, which decides the parts that learn and the
    /// learning rate (2e-3, then 2e-5).</summary>
    public PointLLMTrainingStage TrainingStage { get; set; } = PointLLMTrainingStage.InstructionTuning;

    /// <summary>Gets or sets the most points read (8192); a larger cloud is reduced to this many spread-out points.</summary>
    [PaperDefault(8192, Source = Implementation + ": n = 8192 points per cloud")]
    public int MaxPoints { get; set; } = 8192;

    /// <summary>Gets or sets the values per point (6: x, y, z, then red, green and blue in 0..1).</summary>
    [PaperDefault(6, Source = Implementation + ": d = 6 dimensions per point")]
    public int PointChannels { get; set; } = 6;

    /// <summary>Gets or sets the groups the cloud is divided into, one token each (512).</summary>
    [PaperDefault(512, Source = Implementation + ": m = 513 point features, a class token and one per group")]
    public int PointGroups { get; set; } = 512;

    /// <summary>Gets or sets the points per group (32).</summary>
    public int PointGroupSize { get; set; } = 32;

    /// <summary>Gets or sets the width of the group embedding (256).</summary>
    public int PointGroupDim { get; set; } = 256;

    /// <summary>Gets or sets the point encoder's width (384).</summary>
    [PaperDefault(384, Source = Implementation + ": the point encoder outputs features of c = 384 dimensions")]
    public int PointEncoderDim { get; set; } = 384;

    /// <summary>Gets or sets the point encoder's layers (12).</summary>
    public int PointEncoderLayers { get; set; } = 12;

    /// <summary>Gets or sets the point encoder's attention heads (6).</summary>
    public int PointEncoderHeads { get; set; } = 6;

    /// <summary>Gets or sets the projector's hidden widths (1024 and 2048); its last layer ends at <see cref="LlmHidden"/>.</summary>
    [PaperDefault(new[] { 1024, 2048 }, Source = "Xu et al. 2024, table 5: hidden dimensions 1024 and 2048, the best projector")]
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

    /// <summary>Gets or sets the epsilon of the language model's normalization (1e-6, the published Vicuna v1.1's).</summary>
    public double RmsNormEpsilon { get; set; } = 1e-6;

    /// <summary>Gets or sets the longest sequence of text and point tokens (2048, LLaMA's context); a longer training
    /// conversation is cut there.</summary>
    public int MaxSequenceLength { get; set; } = 2048;

    /// <summary>Gets or sets the most tokens an answer may have when the call does not say (512).</summary>
    public int MaxGenerationLength { get; set; } = 512;
}
