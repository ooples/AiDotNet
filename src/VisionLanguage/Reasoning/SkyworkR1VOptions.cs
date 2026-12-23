using AiDotNet.Attributes;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.Generative;
using AiDotNet.VisionLanguage.InstructionTuned;

namespace AiDotNet.VisionLanguage.Reasoning;

/// <summary>The parts of Skywork R1V that training changes.</summary>
public enum SkyworkTrainedParts
{
    /// <summary>The projector between the vision transformer and the language model. It gave the best results in the reports.</summary>
    Projector = 0,

    /// <summary>The projector and the language model.</summary>
    ProjectorAndLanguageModel = 1,

    /// <summary>The projector and the vision transformer.</summary>
    ProjectorAndVision = 2,

    /// <summary>The whole network.</summary>
    All = 3,
}

/// <summary>Options for Skywork R1V. The defaults are <c>Skywork/Skywork-R1V-38B</c>.</summary>
public class SkyworkR1VOptions : InstructionTunedVLMOptions
{
    private const string Config = "Skywork/Skywork-R1V-38B config.json";

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public SkyworkR1VOptions(SkyworkR1VOptions other)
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
        PatchSize = other.PatchSize;
        DropPathRate = other.DropPathRate;
        DecoderNumHeads = other.DecoderNumHeads;
        DecoderNumKeyValueHeads = other.DecoderNumKeyValueHeads;
        DecoderFfnDim = other.DecoderFfnDim;
        RoPETheta = other.RoPETheta;
        TrainedParts = other.TrainedParts;
        Pretrained = other.Pretrained;
        Tokenizer = other.Tokenizer;
    }

    /// <summary>Initializes a new instance with the published model's values.</summary>
    public SkyworkR1VOptions()
    {
        InstructionArchitectureType = InstructionTunedArchitectureType.MLPProjection;
        ArchitectureType = GenerativeArchitectureType.CausalMultimodal;
        ImageSize = 448;
        VisionDim = 3200;
        DecoderDim = 5120;
        ProjectionDim = 5120;
        NumVisionLayers = 45;
        NumDecoderLayers = 64;
        NumHeads = 40;
        VocabSize = 152064;
        MaxSequenceLength = 131072;
        LanguageModelName = "DeepSeek-R1-Distill-Qwen-32B";
        // The published inference script: 12 tiles and a thumbnail of 256 tokens each, and max_new_tokens.
        MaxVisualTokens = 3328;
        MaxGenerationLength = 64000;
        SystemPrompt = string.Empty;
        DropoutRate = 0.0;
        ImageMean = new[] { 0.485, 0.456, 0.406 };
        ImageStd = new[] { 0.229, 0.224, 0.225 };
        // The first stage of supervised fine-tuning (Skywork R1V report, section 2.1).
        LearningRate = 2e-4;
        WeightDecay = 0.05;
    }

    /// <summary>The attention heads of the vision transformer.</summary>
    [PaperDefault(25, Source = Config + ": vision_config.num_attention_heads")]
    public int VisionNumHeads { get; set; } = 25;

    /// <summary>The feed-forward width of the vision transformer.</summary>
    [PaperDefault(12800, Source = Config + ": vision_config.intermediate_size")]
    public int VisionFfnDim { get; set; } = 12800;

    /// <summary>The side of the square patches the vision transformer cuts each tile into.</summary>
    [PaperDefault(14, Source = Config + ": vision_config.patch_size")]
    public int PatchSize { get; set; } = 14;

    /// <summary>The probability that training skips a branch of the vision transformer's last layer; it grows evenly from 0 in the first
    /// one. It applies when <see cref="TrainedParts"/> includes the vision transformer.</summary>
    public double DropPathRate { get; set; }

    /// <summary>The query heads of the language model.</summary>
    [PaperDefault(40, Source = Config + ": llm_config.num_attention_heads")]
    public int DecoderNumHeads { get; set; } = 40;

    /// <summary>The key and value heads of the language model.</summary>
    [PaperDefault(8, Source = Config + ": llm_config.num_key_value_heads")]
    public int DecoderNumKeyValueHeads { get; set; } = 8;

    /// <summary>The feed-forward width of the language model.</summary>
    [PaperDefault(27648, Source = Config + ": llm_config.intermediate_size")]
    public int DecoderFfnDim { get; set; } = 27648;

    /// <summary>The base of the language model's rotary position frequencies.</summary>
    [PaperDefault(1000000.0, Source = Config + ": llm_config.rope_theta")]
    public double RoPETheta { get; set; } = 1000000.0;

    /// <summary>The parts that training changes. Default: the projector alone, as in the reports.</summary>
    public SkyworkTrainedParts TrainedParts { get; set; } = SkyworkTrainedParts.Projector;

    /// <summary>
    /// The published model to load, such as <c>PretrainedSource.HuggingFace("Skywork/Skywork-R1V-38B")</c> or a local copy: the vision
    /// transformer, the projector, the language model and the tokenizer. Default: null, random weights.
    /// </summary>
    /// <remarks>These options must describe the published network; the default ones do.</remarks>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>
    /// The language model's tokenizer, used instead of the published one. Default: null, the tokenizer of
    /// <see cref="Pretrained"/>. Text needs one of the two; training on token ids does not.
    /// </summary>
    public ITokenizer? Tokenizer { get; set; }
}
