using AiDotNet.Attributes;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.Generative;

namespace AiDotNet.VisionLanguage.InstructionTuned;

/// <summary>Options for LLaVA-NeXT (dynamic high-resolution via AnyRes, stronger reasoning).</summary>
public class LLaVANeXTOptions : InstructionTunedVLMOptions
{
    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public LLaVANeXTOptions(LLaVANeXTOptions other)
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
        DecoderNumHeads = other.DecoderNumHeads;
        DecoderNumKeyValueHeads = other.DecoderNumKeyValueHeads;
        DecoderFfnDim = other.DecoderFfnDim;
        RoPETheta = other.RoPETheta;
        PatchSize = other.PatchSize;
        ImageGridPinpoints = other.ImageGridPinpoints.Select(p => (int[])p.Clone()).ToArray();
        Pretrained = other.Pretrained;
        Tokenizer = other.Tokenizer;
    }

    /// <summary>Initializes a new instance with default values.</summary>
    public LLaVANeXTOptions()
    {
        // llava-hf/llava-v1.6-mistral-7b-hf: CLIP ViT-L/14 at 336 px and Mistral-7B-Instruct-v0.2.
        InstructionArchitectureType = InstructionTunedArchitectureType.MLPProjection;
        ArchitectureType = GenerativeArchitectureType.CausalMultimodal;
        VisionDim = 1024;
        DecoderDim = 4096;
        ProjectionDim = 4096;
        NumVisionLayers = 24;
        NumDecoderLayers = 32;
        NumHeads = 32;
        ImageSize = 336;
        VocabSize = 32064;
        MaxGenerationLength = 512;
        MaxSequenceLength = 32768;
        LanguageModelName = "Mistral-7B-Instruct-v0.2";
        // An overview of 24 x 24 patches and a picture of 48 x 48 with a row end after each row.
        MaxVisualTokens = 2928;
        // The published prompt has no system message of its own.
        SystemPrompt = string.Empty;
        DropoutRate = 0.0;
    }

    /// <summary>The attention heads of the vision tower.</summary>
    public int VisionNumHeads { get; set; } = 16;

    /// <summary>The feed-forward width of the vision tower.</summary>
    public int VisionFfnDim { get; set; } = 4096;

    /// <summary>The query heads of the language model.</summary>
    public int DecoderNumHeads { get; set; } = 32;

    /// <summary>The key and value heads of the language model.</summary>
    public int DecoderNumKeyValueHeads { get; set; } = 8;

    /// <summary>The feed-forward width of the language model.</summary>
    public int DecoderFfnDim { get; set; } = 14336;

    /// <summary>The base of the language model's rotary position frequencies.</summary>
    [PaperDefault(1000000.0, Source = "llava-hf/llava-v1.6-mistral-7b-hf config.json: rope_theta")]
    public double RoPETheta { get; set; } = 1000000.0;

    /// <summary>The side of the square patches the vision tower cuts each tile into.</summary>
    public int PatchSize { get; set; } = 14;

    /// <summary>
    /// The resolutions, as height and width, that an image can be tiled at. The one that keeps the most of the image is used;
    /// more tiles show finer detail and cost more tokens. Each side must be a multiple of
    /// <see cref="GenerativeVLMOptions.ImageSize"/>, the size of a tile.
    /// </summary>
    public int[][] ImageGridPinpoints { get; set; } =
        { new[] { 336, 672 }, new[] { 672, 336 }, new[] { 672, 672 }, new[] { 1008, 336 }, new[] { 336, 1008 } };

    /// <summary>
    /// The published model to load, such as <c>PretrainedSource.HuggingFace("llava-hf/llava-v1.6-mistral-7b-hf")</c> or a local
    /// copy: the vision tower, the projector, the language model and the tokenizer. Default: null, random weights.
    /// </summary>
    /// <remarks>These options must describe the published network; the default ones do.</remarks>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>
    /// The language model's tokenizer, used instead of the published one. Default: null, the tokenizer of
    /// <see cref="Pretrained"/>. Text needs one of the two; training on token ids does not.
    /// </summary>
    public ITokenizer? Tokenizer { get; set; }
}
