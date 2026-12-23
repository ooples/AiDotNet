using AiDotNet.Attributes;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>Options for LEO-VL (Huang et al. 2025). The defaults are the paper's; where it states none, the text says so.</summary>
/// <remarks><b>For Beginners:</b> Set <see cref="Pretrained"/> to Qwen2.5-VL 7B to start from the paper's language model. Smaller
/// numbers build a smaller model with random weights.</remarks>
[DimensionDivisibility(nameof(DecoderDim), nameof(NumHeads))]
[DimensionDivisibility(nameof(NumHeads), nameof(NumKeyValueHeads))]
public class LEOVLOptions : ModelOptions
{
    private const string Lora = "Huang et al. 2025, arXiv v1, table 6: LoRA with rank 16, alpha 16 and dropout 0";
    private const string Inference = "Huang et al. 2025, arXiv v1, table 6: beam search with 5 beams, 256 new tokens, repetition penalty 3";
    private const string Training = "Huang et al. 2025, arXiv v1, table 7: AdamW, learning rate 3e-5, weight decay 0.05, 400 warmup steps, gradient norm 5";

    /// <summary>Initializes a new instance with default values.</summary>
    public LEOVLOptions() { }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public LEOVLOptions(LEOVLOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        Pretrained = other.Pretrained;
        Tokenizer = other.Tokenizer;
        VoxelSize = other.VoxelSize;
        MaxSceneTokens = other.MaxSceneTokens;
        VocabSize = other.VocabSize;
        DecoderDim = other.DecoderDim;
        NumDecoderLayers = other.NumDecoderLayers;
        NumHeads = other.NumHeads;
        NumKeyValueHeads = other.NumKeyValueHeads;
        FeedForwardDim = other.FeedForwardDim;
        MaxSequenceLength = other.MaxSequenceLength;
        LoraRank = other.LoraRank;
        LoraAlpha = other.LoraAlpha;
        LoraDropoutRate = other.LoraDropoutRate;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        WarmupSteps = other.WarmupSteps;
        MaxGradNorm = other.MaxGradNorm;
        AnswerPreferenceWeight = other.AnswerPreferenceWeight;
        ScenePreferenceWeight = other.ScenePreferenceWeight;
        AnswerPreferenceBeta = other.AnswerPreferenceBeta;
        ScenePreferenceBeta = other.ScenePreferenceBeta;
        SystemPrompt = other.SystemPrompt;
        MaxGenerationLength = other.MaxGenerationLength;
        BeamCount = other.BeamCount;
        RepetitionPenalty = other.RepetitionPenalty;
    }

    /// <summary>
    /// Gets or sets the published model whose language model and tokenizer to start from: Qwen2.5-VL 7B Instruct in Hugging
    /// Face's format, such as <c>PretrainedSource.HuggingFace("Qwen/Qwen2.5-VL-7B-Instruct")</c> or a local copy. LEO-VL's own
    /// weights are not published. Default: null, random weights.
    /// </summary>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>Gets or sets the language model's tokenizer, used instead of the one of <see cref="Pretrained"/>. Default:
    /// null.</summary>
    public ITokenizer? Tokenizer { get; set; }

    /// <summary>Gets or sets the edge of a voxel, in the unit of the positions (meters).</summary>
    [PaperDefault(0.2, Source = "Huang et al. 2025, section IV: a voxel size of 0.2 meters")]
    public double VoxelSize { get; set; } = 0.2;

    /// <summary>Gets or sets the most tokens of a scene. Of a larger scene the pillars with the most voxels are kept; the paper
    /// does not say which it keeps.</summary>
    [PaperDefault(750, Source = "Huang et al. 2025, section IV: up to 750 scene tokens")]
    public int MaxSceneTokens { get; set; } = 750;

    /// <summary>Gets or sets the size of the vocabulary (Qwen2.5-VL 7B's).</summary>
    public int VocabSize { get; set; } = 152064;

    /// <summary>Gets or sets the width of the language model, which is also the width of the visual features: Qwen2.5-VL's
    /// encoder ends at it.</summary>
    public int DecoderDim { get; set; } = 3584;

    /// <summary>Gets or sets the number of the language model's layers.</summary>
    public int NumDecoderLayers { get; set; } = 28;

    /// <summary>Gets or sets the number of attention heads.</summary>
    public int NumHeads { get; set; } = 28;

    /// <summary>Gets or sets the number of heads of the keys and values.</summary>
    public int NumKeyValueHeads { get; set; } = 4;

    /// <summary>Gets or sets the width of the feed-forward layers.</summary>
    public int FeedForwardDim { get; set; } = 18944;

    /// <summary>Gets or sets the most positions the language model reads: scene, question and answer together.</summary>
    public int MaxSequenceLength { get; set; } = 32768;

    /// <summary>Gets or sets the rank of the LoRA branches on all projections of the language model; 0 for none.</summary>
    [PaperDefault(16, Source = Lora)]
    public int LoraRank { get; set; } = 16;

    /// <summary>Gets or sets LoRA's alpha: the branches are scaled by alpha/rank.</summary>
    [PaperDefault(16, Source = Lora)]
    public double LoraAlpha { get; set; } = 16;

    /// <summary>Gets or sets the dropout before the LoRA branches.</summary>
    [PaperDefault(0, Source = Lora)]
    public double LoraDropoutRate { get; set; }

    /// <summary>Gets or sets the learning rate.</summary>
    [PaperDefault(3e-5, Source = Training)]
    public double LearningRate { get; set; } = 3e-5;

    /// <summary>Gets or sets AdamW's weight decay.</summary>
    [PaperDefault(0.05, Source = Training)]
    public double WeightDecay { get; set; } = 0.05;

    /// <summary>Gets or sets the number of steps over which the learning rate rises.</summary>
    [PaperDefault(400, Source = Training)]
    public int WarmupSteps { get; set; } = 400;

    /// <summary>Gets or sets the limit of the gradient's norm.</summary>
    [PaperDefault(5, Source = Training)]
    public double MaxGradNorm { get; set; } = 5.0;

    /// <summary>Gets or sets the weight of SceneDPO's term that prefers the right answer. The paper does not state it.</summary>
    public double AnswerPreferenceWeight { get; set; } = 1.0;

    /// <summary>Gets or sets the weight of SceneDPO's term that prefers the right scene. The paper does not state it.</summary>
    public double ScenePreferenceWeight { get; set; } = 1.0;

    /// <summary>Gets or sets the beta of the answer term: how strongly the model stays near the one post-training started from.
    /// The paper does not state it; the default is the usual one of direct preference optimization.</summary>
    public double AnswerPreferenceBeta { get; set; } = 0.1;

    /// <summary>Gets or sets the beta of the scene term. The paper does not state it.</summary>
    public double ScenePreferenceBeta { get; set; } = 0.1;

    /// <summary>Gets or sets the system message of conversations that have none; empty for no message.</summary>
    public string SystemPrompt { get; set; } = "You are a helpful assistant.";

    /// <summary>Gets or sets the most tokens an answer has.</summary>
    [PaperDefault(256, Source = Inference)]
    public int MaxGenerationLength { get; set; } = 256;

    /// <summary>Gets or sets the number of beams.</summary>
    [PaperDefault(5, Source = Inference)]
    public int BeamCount { get; set; } = 5;

    /// <summary>Gets or sets the penalty for repeating a token of the answer.</summary>
    [PaperDefault(3, Source = Inference)]
    public double RepetitionPenalty { get; set; } = 3.0;
}
