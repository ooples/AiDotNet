using AiDotNet.Attributes;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.Generative;
using AiDotNet.VisionLanguage.InstructionTuned;

namespace AiDotNet.VisionLanguage.Reasoning;

/// <summary>Options for Kimi-VL. The defaults are <c>moonshotai/Kimi-VL-A3B-Instruct</c>.</summary>
public class KimiVLOptions : InstructionTunedVLMOptions
{
    private const string Config = "moonshotai/Kimi-VL-A3B-Instruct config.json";

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public KimiVLOptions(KimiVLOptions other)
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
        SpatialMergeSize = other.SpatialMergeSize;
        PositionTableSize = other.PositionTableSize;
        DecoderNumHeads = other.DecoderNumHeads;
        DecoderFfnDim = other.DecoderFfnDim;
        RoPETheta = other.RoPETheta;
        KeyValueRank = other.KeyValueRank;
        PositionFreeHeadDim = other.PositionFreeHeadDim;
        RotaryHeadDim = other.RotaryHeadDim;
        ValueHeadDim = other.ValueHeadDim;
        NumExperts = other.NumExperts;
        NumSharedExperts = other.NumSharedExperts;
        ExpertFfnDim = other.ExpertFfnDim;
        NumExpertsPerToken = other.NumExpertsPerToken;
        ExpertOutputScale = other.ExpertOutputScale;
        NumDenseLayers = other.NumDenseLayers;
        Pretrained = other.Pretrained;
        Tokenizer = other.Tokenizer;
    }

    /// <summary>Initializes a new instance with the published model's values.</summary>
    public KimiVLOptions()
    {
        InstructionArchitectureType = InstructionTunedArchitectureType.MLPProjection;
        ArchitectureType = GenerativeArchitectureType.CausalMultimodal;
        VisionDim = 1152;
        DecoderDim = 2048;
        ProjectionDim = 4608;
        NumVisionLayers = 27;
        NumDecoderLayers = 27;
        NumHeads = 16;
        VocabSize = 163840;
        MaxSequenceLength = 131072;
        // max_new_tokens in the model card's example.
        MaxGenerationLength = 512;
        LanguageModelName = "Moonlight-16B-A3B";
        // in_token_limit in preprocessor_config.json is 4096 patches, four to a token.
        MaxVisualTokens = 1024;
        SystemPrompt = "You are a helpful assistant";
        DropoutRate = 0.0;
        ImageMean = new[] { 0.5, 0.5, 0.5 };
        ImageStd = new[] { 0.5, 0.5, 0.5 };
        // The first stage of joint supervised fine-tuning starts here (Kimi-VL report, section 2.4).
        LearningRate = 2e-5;
        // The report names its optimizer, Muon as Moonlight trained with it, but no value; this is that code's (toy_train.py).
        WeightDecay = 0.1;
    }

    /// <summary>The attention heads of the vision transformer.</summary>
    [PaperDefault(16, Source = Config + ": vision_config.num_attention_heads")]
    public int VisionNumHeads { get; set; } = 16;

    /// <summary>The feed-forward width of the vision transformer.</summary>
    [PaperDefault(4304, Source = Config + ": vision_config.intermediate_size")]
    public int VisionFfnDim { get; set; } = 4304;

    /// <summary>The side of the square patches the vision transformer cuts images into.</summary>
    [PaperDefault(14, Source = Config + ": vision_config.patch_size")]
    public int PatchSize { get; set; } = 14;

    /// <summary>How many patches in each direction are joined into one token of the language model.</summary>
    [PaperDefault(2, Source = Config + ": vision_config.merge_kernel_size")]
    public int SpatialMergeSize { get; set; } = 2;

    /// <summary>The rows and columns of the table of learned positions, which is resized to each image's patches.</summary>
    [PaperDefault(64, Source = Config + ": vision_config.init_pos_emb_height and init_pos_emb_width")]
    public int PositionTableSize { get; set; } = 64;

    /// <summary>The attention heads of the language model.</summary>
    [PaperDefault(16, Source = Config + ": text_config.num_attention_heads")]
    public int DecoderNumHeads { get; set; } = 16;

    /// <summary>The feed-forward width of the language model's layers without experts.</summary>
    [PaperDefault(11264, Source = Config + ": text_config.intermediate_size")]
    public int DecoderFfnDim { get; set; } = 11264;

    /// <summary>The base of the language model's rotary position frequencies.</summary>
    [PaperDefault(800000.0, Source = Config + ": text_config.rope_theta")]
    public double RoPETheta { get; set; } = 800000.0;

    /// <summary>The width of the narrow vector that each token's keys and values are computed from (latent attention). It is what
    /// makes the memory of a long conversation small.</summary>
    [PaperDefault(512, Source = Config + ": text_config.kv_lora_rank")]
    public int KeyValueRank { get; set; } = 512;

    /// <summary>The width of the part of each query and key head that does not know its position.</summary>
    [PaperDefault(128, Source = Config + ": text_config.qk_nope_head_dim")]
    public int PositionFreeHeadDim { get; set; } = 128;

    /// <summary>The width of the part of each query and key head that turns with its position.</summary>
    [PaperDefault(64, Source = Config + ": text_config.qk_rope_head_dim")]
    public int RotaryHeadDim { get; set; } = 64;

    /// <summary>The width of a value head.</summary>
    [PaperDefault(128, Source = Config + ": text_config.v_head_dim")]
    public int ValueHeadDim { get; set; } = 128;

    /// <summary>The experts each layer chooses from: small feed-forward blocks, of which every token uses a few.</summary>
    [PaperDefault(64, Source = Config + ": text_config.n_routed_experts")]
    public int NumExperts { get; set; } = 64;

    /// <summary>The experts of each layer that every token uses.</summary>
    [PaperDefault(2, Source = Config + ": text_config.n_shared_experts")]
    public int NumSharedExperts { get; set; } = 2;

    /// <summary>The feed-forward width of one expert.</summary>
    [PaperDefault(1408, Source = Config + ": text_config.moe_intermediate_size")]
    public int ExpertFfnDim { get; set; } = 1408;

    /// <summary>The experts chosen for each token, at most 16.</summary>
    [PaperDefault(6, Source = Config + ": text_config.num_experts_per_tok")]
    public int NumExpertsPerToken { get; set; } = 6;

    /// <summary>The factor on the chosen experts' output.</summary>
    [PaperDefault(2.446, Source = Config + ": text_config.routed_scaling_factor")]
    public double ExpertOutputScale { get; set; } = 2.446;

    /// <summary>The first layers of the language model, which have one plain feed-forward block instead of experts.</summary>
    [PaperDefault(1, Source = Config + ": text_config.first_k_dense_replace")]
    public int NumDenseLayers { get; set; } = 1;

    /// <summary>
    /// The published model to load, such as <c>PretrainedSource.HuggingFace("moonshotai/Kimi-VL-A3B-Instruct")</c> or a local
    /// copy: the vision transformer, the language model and the tokenizer. Default: null, random weights.
    /// </summary>
    /// <remarks>These options must describe the published network; the default ones do.</remarks>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>
    /// The language model's tokenizer, used instead of the published one. Default: null, the tokenizer of
    /// <see cref="Pretrained"/>. Text needs one of the two; training on token ids does not.
    /// </summary>
    public ITokenizer? Tokenizer { get; set; }
}
