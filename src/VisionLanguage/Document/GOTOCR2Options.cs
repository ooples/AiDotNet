using AiDotNet.Attributes;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.VisionLanguage.Document;

/// <summary>
/// Configuration options for GOT-OCR2, the General OCR Theory model (Wei et al., 2024).
/// </summary>
/// <remarks>
/// <para>
/// GOT-OCR2 has three parts:
/// <list type="bullet">
/// <item>A SAM ViTDet-B image encoder over 1024 px pages: patch 16, 768 wide, 12 blocks, windowed 14x14
/// attention with global attention in blocks 2/5/8/11, and a 256-channel neck.</item>
/// <item>Two stride-2 convolutions that reduce the page to 256 image tokens.</item>
/// <item>The Qwen-0.5B decoder: 1024 wide, 24 layers, 16 heads with 16 KV heads, a SiLU-gated FFN of 2816,
/// RoPE theta 1e6, and a 151860-token vocabulary.</item>
/// </list>
/// These are the defaults of HF <c>GotOcr2Config</c>.
/// </para>
/// <para>
/// The inherited options mean the following here: <see cref="AiDotNet.VisionLanguage.Generative.GenerativeVLMOptions.VisionDim"/>,
/// <see cref="AiDotNet.VisionLanguage.Generative.GenerativeVLMOptions.NumVisionLayers"/> and <see cref="AiDotNet.VisionLanguage.Generative.GenerativeVLMOptions.NumHeads"/> describe the
/// ViTDet encoder. <see cref="AiDotNet.VisionLanguage.Generative.GenerativeVLMOptions.DecoderDim"/> and
/// <see cref="AiDotNet.VisionLanguage.Generative.GenerativeVLMOptions.NumDecoderLayers"/> describe the Qwen decoder.
/// <see cref="AiDotNet.VisionLanguage.Generative.GenerativeVLMOptions.MaxSequenceLength"/> bounds the full prompt plus answer.
/// By default any number of pages that fits the context can be read. Set <see cref="DocumentVLMOptions.MaxPages"/>
/// to a positive integer to limit the pages per request. The squares cut from one image count as one page.
/// </para>
/// <para>
/// <see cref="DocumentVLMOptions.MaxOutputTokens"/> and
/// <see cref="AiDotNet.VisionLanguage.Generative.GenerativeVLMOptions.MaxGenerationLength"/> both default to 4096.
/// Set either option to change the answer budget. If both differ from the default they must agree.
/// An explicit MaxNewTokens on an individual request overrides this budget within the available context.
/// </para>
/// </remarks>
public class GOTOCR2Options : DocumentVLMOptions
{
    private const int PublishedAnswerLength = 4096;

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    public GOTOCR2Options(GOTOCR2Options other)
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
        IsOcrFree = other.IsOcrFree;
        MaxPages = other.MaxPages;
        MaxOutputTokens = other.MaxOutputTokens;
        PatchSize = other.PatchSize;
        VisionMlpDim = other.VisionMlpDim;
        WindowSize = other.WindowSize;
        GlobalAttentionEvery = other.GlobalAttentionEvery;
        NeckChannels = other.NeckChannels;
        DecoderHeads = other.DecoderHeads;
        DecoderKeyValueHeads = other.DecoderKeyValueHeads;
        DecoderFeedForwardDim = other.DecoderFeedForwardDim;
        RopeTheta = other.RopeTheta;
        RmsNormEpsilon = other.RmsNormEpsilon;
        FormatOutput = other.FormatOutput;
        SystemPrompt = other.SystemPrompt;
        Pretrained = other.Pretrained;
        Tokenizer = other.Tokenizer;
    }

    /// <summary>Creates the published GOT-OCR2 configuration.</summary>
    public GOTOCR2Options()
    {
        ImageSize = 1024;
        VisionDim = 768;
        NumVisionLayers = 12;
        NumHeads = 12;
        DecoderDim = 1024;
        NumDecoderLayers = 24;
        VocabSize = 151860;
        MaxSequenceLength = 32768;
        MaxGenerationLength = PublishedAnswerLength;
        MaxOutputTokens = PublishedAnswerLength;
        MaxPages = int.MaxValue;
        DropoutRate = 0;
    }

    /// <summary>ViTDet patch size, also the encoder's stride. Defaults to 16.</summary>
    public int PatchSize { get; set; } = 16;

    /// <summary>ViTDet MLP width. Defaults to 3072.</summary>
    public int VisionMlpDim { get; set; } = 3072;

    /// <summary>Side of ViTDet's windowed-attention windows. Defaults to 14.</summary>
    public int WindowSize { get; set; } = 14;

    /// <summary>
    /// Every N-th ViTDet block attends globally; the rest use windows. Defaults to 3, which gives blocks 2, 5, 8
    /// and 11 of 12.
    /// </summary>
    public int GlobalAttentionEvery { get; set; } = 3;

    /// <summary>Channels of ViTDet's neck output. Defaults to 256.</summary>
    public int NeckChannels { get; set; } = 256;

    /// <summary>Qwen decoder query heads. Defaults to 16.</summary>
    [PaperDefault(16, Source = "stepfun-ai/GOT-OCR-2.0-hf config.json: text_config.num_attention_heads")]
    public int DecoderHeads { get; set; } = 16;

    /// <summary>Qwen decoder key/value heads. Defaults to 16: Qwen-0.5B does not group its keys and values.</summary>
    [PaperDefault(16, Source = "stepfun-ai/GOT-OCR-2.0-hf config.json: text_config.num_key_value_heads")]
    public int DecoderKeyValueHeads { get; set; } = 16;

    /// <summary>Qwen decoder SiLU-gated feed-forward width. Defaults to 2816.</summary>
    [PaperDefault(2816, Source = "stepfun-ai/GOT-OCR-2.0-hf config.json: text_config.intermediate_size")]
    public int DecoderFeedForwardDim { get; set; } = 2816;

    /// <summary>Rotary embedding base. Defaults to 1,000,000.</summary>
    [PaperDefault(1000000.0, Source = "stepfun-ai/GOT-OCR-2.0-hf config.json: text_config.rope_theta")]
    public double RopeTheta { get; set; } = 1_000_000.0;

    /// <summary>RMSNorm epsilon. Defaults to 1e-6.</summary>
    public double RmsNormEpsilon { get; set; } = 1e-6;

    /// <summary>
    /// When true, the query is "OCR with format: ", which asks for formatted output (Markdown, LaTeX, music
    /// notation). Otherwise it is "OCR: " for plain text. Defaults to false, the processor's default.
    /// </summary>
    public bool FormatOutput { get; set; }

    /// <summary>The system message, used unless a conversation brings its own; empty for none. Defaults to the published one.</summary>
    public string SystemPrompt { get; set; } = "You should follow the instructions carefully and explain your answers in detail.";

    /// <summary>The published weights to load, such as <c>PretrainedSource.HuggingFace("stepfun-ai/GOT-OCR-2.0-hf")</c>, with
    /// their tokenizer. Null (the default) starts from random weights.</summary>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>The tokenizer, when it does not come from <see cref="Pretrained"/>. Text needs one of the two.</summary>
    public ITokenizer? Tokenizer { get; set; }

    // Keep the two settings independent for copying and deserialization. A legacy caller
    // that supplies only MaxGenerationLength must not be overridden by the alias default.
    internal int AnswerLength
    {
        get
        {
            if (MaxGenerationLength <= 0)
                throw new ArgumentException("MaxGenerationLength must be positive.", nameof(MaxGenerationLength));
            if (MaxOutputTokens <= 0)
                throw new ArgumentException("MaxOutputTokens must be positive.", nameof(MaxOutputTokens));
            if (MaxGenerationLength != PublishedAnswerLength && MaxOutputTokens != PublishedAnswerLength &&
                MaxGenerationLength != MaxOutputTokens)
                throw new ArgumentException(
                    $"MaxOutputTokens ({MaxOutputTokens}) and MaxGenerationLength ({MaxGenerationLength}) must agree when both differ from {PublishedAnswerLength}.",
                    nameof(MaxOutputTokens));
            return MaxOutputTokens == PublishedAnswerLength ? MaxGenerationLength : MaxOutputTokens;
        }
    }

    /// <summary>Throws if the configuration cannot build GOT-OCR2.</summary>
    public void Validate()
    {
        if (PatchSize <= 0 || ImageSize <= 0 || ImageSize % PatchSize != 0)
            throw new ArgumentException($"ImageSize ({ImageSize}) must be a positive multiple of PatchSize ({PatchSize}).", nameof(ImageSize));
        if ((ImageSize / PatchSize) % 4 != 0)
            throw new ArgumentException($"The {ImageSize / PatchSize}-wide patch grid must be a multiple of 4 for the projector's two stride-2 convolutions.", nameof(ImageSize));
        if (VisionDim <= 0 || NumHeads <= 0 || VisionDim % NumHeads != 0)
            throw new ArgumentException($"VisionDim ({VisionDim}) must be a positive multiple of NumHeads ({NumHeads}).", nameof(NumHeads));
        if (NumVisionLayers <= 0 || VisionMlpDim <= 0 || WindowSize <= 0 || NeckChannels <= 0)
            throw new ArgumentException("NumVisionLayers, VisionMlpDim, WindowSize and NeckChannels must be positive.", nameof(NumVisionLayers));
        if (GlobalAttentionEvery < 2 || GlobalAttentionEvery > NumVisionLayers)
            throw new ArgumentException($"GlobalAttentionEvery ({GlobalAttentionEvery}) must be within 2..NumVisionLayers ({NumVisionLayers}).", nameof(GlobalAttentionEvery));
        if (DecoderDim <= 0 || DecoderHeads <= 0 || DecoderDim % DecoderHeads != 0 || (DecoderDim / DecoderHeads) % 2 != 0)
            throw new ArgumentException($"DecoderDim ({DecoderDim}) must split into an even head width over DecoderHeads ({DecoderHeads}).", nameof(DecoderHeads));
        if (DecoderKeyValueHeads <= 0 || DecoderHeads % DecoderKeyValueHeads != 0)
            throw new ArgumentException($"DecoderHeads ({DecoderHeads}) must be a multiple of DecoderKeyValueHeads ({DecoderKeyValueHeads}).", nameof(DecoderKeyValueHeads));
        if (NumDecoderLayers <= 0 || DecoderFeedForwardDim <= 0)
            throw new ArgumentException("NumDecoderLayers and DecoderFeedForwardDim must be positive.", nameof(NumDecoderLayers));
        if (RopeTheta <= 0 || RmsNormEpsilon <= 0)
            throw new ArgumentException("RopeTheta and RmsNormEpsilon must be positive.", nameof(RopeTheta));
        int imageTokens = (ImageSize / PatchSize / 4) * (ImageSize / PatchSize / 4);
        if (imageTokens + 64 > MaxSequenceLength)
            throw new ArgumentException($"{imageTokens} image tokens leave too little of MaxSequenceLength ({MaxSequenceLength}) for the prompt and answer.", nameof(MaxSequenceLength));
        _ = AnswerLength;
        if (MaxPages <= 0)
            throw new ArgumentException("MaxPages must be positive.", nameof(MaxPages));
        if (VocabSize <= 0)
            throw new ArgumentException("VocabSize must be positive.", nameof(VocabSize));
        if (!(DropoutRate >= 0 && DropoutRate < 1))
            throw new ArgumentException($"DropoutRate ({DropoutRate}) must be at least 0 and below 1.", nameof(DropoutRate));
        if (!(LearningRate > 0) || double.IsInfinity(LearningRate) || !(WeightDecay >= 0) || double.IsInfinity(WeightDecay))
            throw new ArgumentException("LearningRate must be positive and WeightDecay must not be negative.", nameof(LearningRate));
        if (ImageMean is not { Length: 3 } || ImageMean.Any(v => double.IsNaN(v) || double.IsInfinity(v)))
            throw new ArgumentException("ImageMean needs three finite values.", nameof(ImageMean));
        if (ImageStd is not { Length: 3 } || ImageStd.Any(v => !(v > 0) || double.IsInfinity(v)))
            throw new ArgumentException("ImageStd needs three finite, positive values.", nameof(ImageStd));
        if (SystemPrompt is null)
            throw new ArgumentException("SystemPrompt must not be null; use an empty text for no system message.", nameof(SystemPrompt));
        var defaults = new DocumentVLMOptions();
        if (IsOcrFree != defaults.IsOcrFree || ArchitectureType != defaults.ArchitectureType)
            throw new ArgumentException("GOT-OCR2 always reads the image itself, without another OCR step, and its architecture type is fixed.", nameof(IsOcrFree));
    }
}
