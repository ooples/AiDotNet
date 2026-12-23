using AiDotNet.Attributes;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>Options for 3DGraphLLM (Zemskova and Yudin 2024). The defaults are the published model's.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> To use the published model, set <see cref="Pretrained"/> and <see cref="Checkpoint"/>. Smaller
/// numbers build a smaller model with random weights.</para>
/// </remarks>
[DimensionDivisibility(nameof(DecoderDim), nameof(NumHeads))]
[DimensionDivisibility(nameof(NumHeads), nameof(NumKeyValueHeads))]
public class ThreeDGraphLLMOptions : ModelOptions
{
    private const string Paper = "Zemskova and Yudin 2024, section 4";

    /// <summary>Initializes a new instance with default values.</summary>
    public ThreeDGraphLLMOptions() { }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public ThreeDGraphLLMOptions(ThreeDGraphLLMOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        Pretrained = other.Pretrained;
        Checkpoint = other.Checkpoint;
        Tokenizer = other.Tokenizer;
        PointFeatureDim = other.PointFeatureDim;
        ImageFeatureDim = other.ImageFeatureDim;
        RelationFeatureDim = other.RelationFeatureDim;
        MaxObjects = other.MaxObjects;
        NumNeighbors = other.NumNeighbors;
        DuplicateIoU = other.DuplicateIoU;
        MinNeighborDistance = other.MinNeighborDistance;
        VocabSize = other.VocabSize;
        DecoderDim = other.DecoderDim;
        NumDecoderLayers = other.NumDecoderLayers;
        NumHeads = other.NumHeads;
        NumKeyValueHeads = other.NumKeyValueHeads;
        FeedForwardDim = other.FeedForwardDim;
        RoPETheta = other.RoPETheta;
        MaxSequenceLength = other.MaxSequenceLength;
        LoraRank = other.LoraRank;
        LoraAlpha = other.LoraAlpha;
        LoraDropoutRate = other.LoraDropoutRate;
        RelationDropoutRate = other.RelationDropoutRate;
        ShuffleObjects = other.ShuffleObjects;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        MaxGradNorm = other.MaxGradNorm;
        SystemPrompt = other.SystemPrompt;
        MaxGenerationLength = other.MaxGenerationLength;
        BeamCount = other.BeamCount;
        RepetitionPenalty = other.RepetitionPenalty;
    }

    /// <summary>
    /// Gets or sets the published language model to load with its tokenizer: Llama-3-8B-Instruct in Hugging Face's format, such as
    /// <c>PretrainedSource.HuggingFace("meta-llama/Meta-Llama-3-8B-Instruct")</c> or a local copy. Default: null, random weights.
    /// </summary>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>
    /// Gets or sets the published 3DGraphLLM weights to load over <see cref="Pretrained"/>:
    /// <c>PretrainedSource.HuggingFace("wingrune/3DGraphLLM")</c>, or a local folder with its <c>3dgraphllm.pth</c>. They hold the
    /// projections, the LoRA branches, the token table and the output head. Default: null.
    /// </summary>
    public PretrainedSource? Checkpoint { get; set; }

    /// <summary>Gets or sets the language model's tokenizer, used instead of the one of <see cref="Pretrained"/>. The model adds
    /// its object tokens itself. Default: null.</summary>
    public ITokenizer? Tokenizer { get; set; }

    /// <summary>Gets or sets the width of an object's point-cloud feature (Uni3D's 1024).</summary>
    public int PointFeatureDim { get; set; } = 1024;

    /// <summary>Gets or sets the width of an object's image feature (DINOv2's 1024).</summary>
    public int ImageFeatureDim { get; set; } = 1024;

    /// <summary>Gets or sets the width of a relation's feature (VL-SAT's 512).</summary>
    public int RelationFeatureDim { get; set; } = 512;

    /// <summary>Gets or sets the most objects a scene can have; each has a token of its own, <c>&lt;OBJ000&gt;</c> onwards (150).</summary>
    public int MaxObjects { get; set; } = 150;

    /// <summary>Gets or sets how many nearest neighbors an object is described with (2).</summary>
    [PaperDefault(2, Source = Paper + ": k = 2 nearest neighbors")]
    public int NumNeighbors { get; set; } = 2;

    /// <summary>Gets or sets the overlap above which an object counts as a duplicate of a later one and is nobody's neighbor (0.99).</summary>
    [PaperDefault(0.99, Source = "Zemskova and Yudin 2024, appendix A: an NMS filter with an IoU threshold of 0.99")]
    public double DuplicateIoU { get; set; } = 0.99;

    /// <summary>Gets or sets the least distance of a neighbor, in the boxes' unit (0.01, one centimeter).</summary>
    [PaperDefault(0.01, Source = Paper + ": a minimum distance between nearest neighbors of 1 cm")]
    public double MinNeighborDistance { get; set; } = 0.01;

    /// <summary>Gets or sets the language model's vocabulary, without the objects' tokens (Llama 3's 128256).</summary>
    public int VocabSize { get; set; } = 128256;

    /// <summary>Gets or sets the language model's width (4096).</summary>
    public int DecoderDim { get; set; } = 4096;

    /// <summary>Gets or sets the language model's layers (32).</summary>
    public int NumDecoderLayers { get; set; } = 32;

    /// <summary>Gets or sets the language model's query heads (32).</summary>
    public int NumHeads { get; set; } = 32;

    /// <summary>Gets or sets the language model's key and value heads (8).</summary>
    public int NumKeyValueHeads { get; set; } = 8;

    /// <summary>Gets or sets the language model's feed-forward width (14336).</summary>
    public int FeedForwardDim { get; set; } = 14336;

    /// <summary>Gets or sets the base of the language model's rotary position frequencies (500000).</summary>
    public double RoPETheta { get; set; } = 500000;

    /// <summary>Gets or sets the most tokens the language model reads, scene, conversation and answer together (8192).</summary>
    public int MaxSequenceLength { get; set; } = 8192;

    /// <summary>Gets or sets the rank of the LoRA branches that adapt the language model (16); 0 for none.</summary>
    [PaperDefault(16, Source = Paper + ": LoRA with a rank of 16")]
    public int LoraRank { get; set; } = 16;

    /// <summary>Gets or sets LoRA's alpha; the branches are scaled by alpha / rank (16).</summary>
    public double LoraAlpha { get; set; } = 16;

    /// <summary>Gets or sets the dropout rate on the LoRA branches' inputs (0.05).</summary>
    public double LoraDropoutRate { get; set; } = 0.05;

    /// <summary>Gets or sets the dropout rate in the relations' projection (0.1).</summary>
    public double RelationDropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets whether each training step numbers the objects anew at random, as the published training does, so that
    /// the model learns the numbers as names and not as places. Default: true.</summary>
    public bool ShuffleObjects { get; set; } = true;

    /// <summary>Gets or sets the learning rate of the model's own optimizer (the paper's 5e-6; the released training script
    /// uses 2e-5).</summary>
    [PaperDefault(5e-6, Source = Paper + ": an initial learning rate of 5e-6")]
    public double LearningRate { get; set; } = 5e-6;

    /// <summary>Gets or sets the weight decay of the model's own optimizer (0.02).</summary>
    public double WeightDecay { get; set; } = 0.02;

    /// <summary>Gets or sets the gradient norm training clips to (0.01).</summary>
    public double MaxGradNorm { get; set; } = 0.01;

    /// <summary>Gets or sets the text before the scene's description.</summary>
    public string SystemPrompt { get; set; } = "A chat between a curious user and an artificial intelligence assistant. The assistant gives "
        + "helpful, detailed, and polite answers to the user's questions.";

    /// <summary>Gets or sets the most tokens an answer has unless the caller sets another number (64).</summary>
    public int MaxGenerationLength { get; set; } = 64;

    /// <summary>Gets or sets the beams an answer is searched with unless the caller sets another number (5).</summary>
    public int BeamCount { get; set; } = 5;

    /// <summary>Gets or sets how strongly an answer avoids repeating its tokens unless the caller sets another number (3).</summary>
    public double RepetitionPenalty { get; set; } = 3.0;
}
