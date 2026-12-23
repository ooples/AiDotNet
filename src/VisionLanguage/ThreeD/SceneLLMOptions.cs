using AiDotNet.Attributes;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>Scene-LLM's two training stages (Fu et al. 2024, section 4.2).</summary>
public enum SceneLLMTrainingStage
{
    /// <summary>Feature alignment: only the projection trains, on 3D frames and their descriptions.</summary>
    FeatureAlignment,

    /// <summary>Finetuning: the projection and the language model train, on frames and whole scenes.</summary>
    Finetuning,
}

/// <summary>Options for Scene-LLM (Fu et al. 2024). The defaults are the paper's; where it states none, the text says so.</summary>
/// <remarks><b>For Beginners:</b> Set <see cref="Pretrained"/> to Llama 2 7B to start from the paper's language model. Smaller
/// numbers build a smaller model with random weights.</remarks>
[DimensionDivisibility(nameof(DecoderDim), nameof(NumHeads))]
[DimensionDivisibility(nameof(NumHeads), nameof(NumKeyValueHeads))]
public class SceneLLMOptions : ModelOptions
{
    private const string Projection = "Fu et al. 2024, supplement 15.1: 1024 CLIP-H/14 values with color and position, projected through 768";

    /// <summary>Initializes a new instance with default values.</summary>
    public SceneLLMOptions() { }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public SceneLLMOptions(SceneLLMOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        Pretrained = other.Pretrained;
        Tokenizer = other.Tokenizer;
        TrainingStage = other.TrainingStage;
        SemanticFeatureDim = other.SemanticFeatureDim;
        VoxelSize = other.VoxelSize;
        ClusterNeighbors = other.ClusterNeighbors;
        ProjectorHiddenDim = other.ProjectorHiddenDim;
        VocabSize = other.VocabSize;
        DecoderDim = other.DecoderDim;
        NumDecoderLayers = other.NumDecoderLayers;
        NumHeads = other.NumHeads;
        NumKeyValueHeads = other.NumKeyValueHeads;
        FeedForwardDim = other.FeedForwardDim;
        MaxSequenceLength = other.MaxSequenceLength;
        MaxGenerationLength = other.MaxGenerationLength;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        MaxGradNorm = other.MaxGradNorm;
    }

    /// <summary>
    /// Gets or sets the published language model to start from, with its tokenizer: Llama 2 7B in Hugging Face's format, such as
    /// <c>PretrainedSource.HuggingFace("meta-llama/Llama-2-7b-hf")</c> or a local copy. Scene-LLM's own weights are not published.
    /// Default: null, random weights.
    /// </summary>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>Gets or sets the language model's tokenizer, used instead of the one of <see cref="Pretrained"/>. The model adds
    /// its two scene marks itself. Default: null.</summary>
    public ITokenizer? Tokenizer { get; set; }

    /// <summary>Gets or sets which parts train.</summary>
    public SceneLLMTrainingStage TrainingStage { get; set; } = SceneLLMTrainingStage.Finetuning;

    /// <summary>Gets or sets the width of a point's semantic feature (CLIP-H/14's 1024).</summary>
    [PaperDefault(1024, Source = Projection)]
    public int SemanticFeatureDim { get; set; } = 1024;

    /// <summary>Gets or sets the edge of a voxel, in the unit of the positions (meters).</summary>
    [PaperDefault(0.18, Source = "Fu et al. 2024, section 5.2: a fixed voxel downsample resolution of 0.18")]
    public double VoxelSize { get; set; } = 0.18;

    /// <summary>Gets or sets how many nearest neighbors of a point belong to its cluster within a voxel. The paper does not state
    /// it.</summary>
    public int ClusterNeighbors { get; set; } = 8;

    /// <summary>Gets or sets the width between the projection's two layers.</summary>
    [PaperDefault(768, Source = Projection)]
    public int ProjectorHiddenDim { get; set; } = 768;

    /// <summary>Gets or sets the size of the language model's vocabulary, without the two scene marks (Llama 2's).</summary>
    public int VocabSize { get; set; } = 32000;

    /// <summary>Gets or sets the width of the language model.</summary>
    public int DecoderDim { get; set; } = 4096;

    /// <summary>Gets or sets the number of the language model's layers.</summary>
    public int NumDecoderLayers { get; set; } = 32;

    /// <summary>Gets or sets the number of attention heads.</summary>
    public int NumHeads { get; set; } = 32;

    /// <summary>Gets or sets the number of heads of the keys and values.</summary>
    public int NumKeyValueHeads { get; set; } = 32;

    /// <summary>Gets or sets the width of the feed-forward layers.</summary>
    public int FeedForwardDim { get; set; } = 11008;

    /// <summary>Gets or sets the most positions the language model reads: scene, question and answer together.</summary>
    [PaperDefault(4096, Source = "Fu et al. 2024, section 5.2: the max token length of Llama 2 is 4096")]
    public int MaxSequenceLength { get; set; } = 4096;

    /// <summary>Gets or sets the most tokens an answer has. The paper does not state it.</summary>
    public int MaxGenerationLength { get; set; } = 256;

    /// <summary>Gets or sets the learning rate; null for the paper's of the training stage: 1e-5 for feature alignment and 2e-5
    /// for finetuning.</summary>
    public double? LearningRate { get; set; }

    /// <summary>Gets or sets AdamW's weight decay. The paper does not state it; the default is PyTorch's.</summary>
    public double WeightDecay { get; set; } = 0.01;

    /// <summary>Gets or sets the limit of the gradient's norm. The paper does not state one.</summary>
    public double MaxGradNorm { get; set; } = 1.0;
}
