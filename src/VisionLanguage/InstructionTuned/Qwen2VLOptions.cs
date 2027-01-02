using AiDotNet.Attributes;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.Generative;

namespace AiDotNet.VisionLanguage.InstructionTuned;

/// <summary>Options for Qwen2-VL. The defaults are <c>Qwen/Qwen2-VL-7B-Instruct</c>.</summary>
/// <remarks>
/// <c>ImageSize</c> is 0 here: an image is read at about its own size. Any other value reads every
/// image at that square, in whole tokens and between <see cref="MinPixels"/> and <see cref="MaxPixels"/>.
/// </remarks>
public class Qwen2VLOptions : InstructionTunedVLMOptions
{
    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public Qwen2VLOptions(Qwen2VLOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        ImageSize = other.ImageSize;
        VisionDim = other.VisionDim;
        DecoderDim = other.DecoderDim;
        NumVisionLayers = other.NumVisionLayers;
        NumDecoderLayers = other.NumDecoderLayers;
        NumHeads = other.NumHeads;
        VocabSize = other.VocabSize;
        MaxSequenceLength = other.MaxSequenceLength;
        MaxGenerationLength = other.MaxGenerationLength;
        DropoutRate = other.DropoutRate;
        ArchitectureType = other.ArchitectureType;
        ImageMean = other.ImageMean;
        ImageStd = other.ImageStd;
        ModelPath = other.ModelPath;
        OnnxOptions = other.OnnxOptions;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        InstructionArchitectureType = other.InstructionArchitectureType;
        ProjectionDim = other.ProjectionDim;
        LanguageModelName = other.LanguageModelName;
        MaxVisualTokens = other.MaxVisualTokens;
        SystemPrompt = other.SystemPrompt;
        VisionNumHeads = other.VisionNumHeads;
        VisionFfnDim = other.VisionFfnDim;
        DecoderNumKeyValueHeads = other.DecoderNumKeyValueHeads;
        DecoderFfnDim = other.DecoderFfnDim;
        RoPETheta = other.RoPETheta;
        RotarySections = (int[])other.RotarySections.Clone();
        TieWordEmbeddings = other.TieWordEmbeddings;
        PatchSize = other.PatchSize;
        TemporalPatchSize = other.TemporalPatchSize;
        SpatialMergeSize = other.SpatialMergeSize;
        MinPixels = other.MinPixels;
        MaxPixels = other.MaxPixels;
        Pretrained = other.Pretrained;
        Tokenizer = other.Tokenizer;
    }

    /// <summary>Initializes a new instance with default values.</summary>
    public Qwen2VLOptions()
    {
        InstructionArchitectureType = InstructionTunedArchitectureType.MLPProjection;
        ArchitectureType = GenerativeArchitectureType.CausalMultimodal;
        ImageSize = 0;
        VisionDim = 1280;
        DecoderDim = 3584;
        // The hidden width of the merger: VisionDim times the four patches joined into a token.
        ProjectionDim = 5120;
        NumVisionLayers = 32;
        NumDecoderLayers = 28;
        NumHeads = 28;
        VocabSize = 152064;
        MaxSequenceLength = 32768;
        // max_new_tokens in the model card's examples.
        MaxGenerationLength = 128;
        LanguageModelName = "Qwen2-7B-Instruct";
        MaxVisualTokens = 16384;
        SystemPrompt = "You are a helpful assistant.";
        DropoutRate = 0.0;
    }

    /// <summary>The attention heads of the vision transformer.</summary>
    public int VisionNumHeads { get; set; } = 16;

    /// <summary>The feed-forward width of the vision transformer.</summary>
    public int VisionFfnDim { get; set; } = 5120;

    /// <summary>The key and value heads of the language model; <see cref="GenerativeVLMCoreOptions.NumHeads"/> are its query heads.</summary>
    public int DecoderNumKeyValueHeads { get; set; } = 4;

    /// <summary>The feed-forward width of the language model.</summary>
    public int DecoderFfnDim { get; set; } = 18944;

    /// <summary>The base of the language model's rotary position frequencies.</summary>
    [PaperDefault(1000000.0, Source = "Qwen/Qwen2-VL-7B-Instruct config.json: rope_theta")]
    public double RoPETheta { get; set; } = 1000000.0;

    /// <summary>
    /// How many of the language model's rotary frequencies follow time, height and width (M-RoPE). They add up to half the
    /// width of an attention head.
    /// </summary>
    public int[] RotarySections { get; set; } = { 16, 24, 24 };

    /// <summary>Whether the language model scores tokens with its token table, as the 2B model does; the 7B model has a
    /// separate output layer.</summary>
    public bool TieWordEmbeddings { get; set; }

    /// <summary>The side of the square patches the vision transformer cuts images into.</summary>
    public int PatchSize { get; set; } = 14;

    /// <summary>The frames a patch covers; a still image fills all of them.</summary>
    public int TemporalPatchSize { get; set; } = 2;

    /// <summary>How many patches in each direction are joined into one token of the language model.</summary>
    public int SpatialMergeSize { get; set; } = 2;

    /// <summary>The fewest pixels an image is read at; smaller images are enlarged.</summary>
    public int MinPixels { get; set; } = 3136;

    /// <summary>
    /// The most pixels an image is read at; larger images are shrunk. Lower it to save time and memory: the model card
    /// suggests 1280 * 28 * 28. <see cref="InstructionTunedVLMOptions.MaxVisualTokens"/> limits the same size in tokens.
    /// </summary>
    public int MaxPixels { get; set; } = 12845056;

    /// <summary>
    /// The published model to load, such as <c>PretrainedSource.HuggingFace("Qwen/Qwen2-VL-7B-Instruct")</c> or a local copy:
    /// the vision transformer, the language model and the tokenizer. Default: null, random weights.
    /// </summary>
    /// <remarks>These options must describe the published network; the default ones do.</remarks>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>
    /// The language model's tokenizer, used instead of the published one. Default: null, the tokenizer of
    /// <see cref="Pretrained"/>. Text needs one of the two; training on token ids does not.
    /// </summary>
    public ITokenizer? Tokenizer { get; set; }
}
