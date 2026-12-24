using AiDotNet.Attributes;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.VisionLanguage.Document;

/// <summary>
/// Configuration options for mPLUG-DocOwl: modular MLLM for document understanding with visual abstractor.
/// </summary>
/// <remarks>
/// <para>The native model reads one image per page and 64 queries per image. The default budget
/// is 128 generated tokens. Change MaxGenerationLength or MaxOutputTokens (whose inherited default
/// of 4096 means no override). Two non-default values must agree. MaxNewTokens on a request can
/// override the default within MaxSequenceLength, which includes the prompt and the visual prefix.</para>
/// </remarks>
public class MPLUGDocOwlOptions : DocumentVLMOptions
{
    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public MPLUGDocOwlOptions(MPLUGDocOwlOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        Tokenizer = other.Tokenizer;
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
        ImageMean = other.ImageMean?.ToArray() ?? throw new ArgumentNullException(nameof(other.ImageMean));
        ImageStd = other.ImageStd?.ToArray() ?? throw new ArgumentNullException(nameof(other.ImageStd));
        ModelPath = other.ModelPath;
        OnnxOptions = other.OnnxOptions;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        IsOcrFree = other.IsOcrFree;
        MaxPages = other.MaxPages;
        MaxOutputTokens = other.MaxOutputTokens;
        AbstractorIntermediate = other.AbstractorIntermediate;
        AbstractorDim = other.AbstractorDim;
        NumAbstractorLayers = other.NumAbstractorLayers;
    }

    /// <summary>Initializes a new instance with default values.</summary>
    public MPLUGDocOwlOptions()
    {
        VisionDim = 1024;
        DecoderDim = 4096;
        NumVisionLayers = 24;
        NumDecoderLayers = 32;
        NumHeads = 32;
        ImageSize = 448;
        VocabSize = 32000;
    }

    /// <summary>Gets or sets the visual abstractor dimension.</summary>
    [PaperDefault(1024, Source = "X-PLUG/mPLUG-Owl 0f3068f, MplugOwlVisualAbstractorConfig.hidden_size")]
    public int AbstractorDim { get; set; } = 1024;

    /// <summary>Gets or sets the number of abstractor layers.</summary>
    [PaperDefault(6, Source = "X-PLUG/mPLUG-Owl 0f3068f, MplugOwlVisualAbstractorConfig.num_hidden_layers")]
    public int NumAbstractorLayers { get; set; } = 6;

    /// <summary>
    /// Tokenizer paired with the LLaMA vocabulary. Numeric training and image-only generation can use
    /// LLaMA BOS and EOS ids without one. Text questions and decoded answers require a tokenizer.
    /// </summary>
    public ITokenizer? Tokenizer { get; set; }

    // Retain both inherited defaults. Either option may select the budget, and
    // a request can explicitly override it within the decoder context.
    internal int AnswerLength
    {
        get
        {
            if (MaxOutputTokens <= 0) throw new ArgumentOutOfRangeException(nameof(MaxOutputTokens));
            if (MaxGenerationLength <= 0) throw new ArgumentOutOfRangeException(nameof(MaxGenerationLength));
            if (MaxOutputTokens != 4096 && MaxGenerationLength != 128 && MaxOutputTokens != MaxGenerationLength)
                throw new ArgumentException("MaxGenerationLength and MaxOutputTokens disagree.", nameof(MaxOutputTokens));
            return MaxOutputTokens == 4096 ? MaxGenerationLength : MaxOutputTokens;
        }
    }

    // A published checkpoint carries its own abstractor MLP width. In particular, the
    // released 7B model uses 2816, whereas the reference class defaults to four times the width.
    internal int? AbstractorIntermediate { get; set; }
    internal int IntermediateWidth => AbstractorIntermediate
        ?? (this is UReaderOptions && AbstractorDim == 1024 ? 2816 : checked(4 * AbstractorDim));
    internal int VisualHeads => Math.Min(16, NumHeads);
    internal int DecoderIntermediate => checked(((8 * DecoderDim / 3 + 255) / 256) * 256);

    internal void ValidateNative()
    {
        _ = AnswerLength;
        if (!(LearningRate > 0) || double.IsInfinity(LearningRate)) throw new ArgumentOutOfRangeException(nameof(LearningRate));
        if (!(WeightDecay >= 0) || double.IsInfinity(WeightDecay)) throw new ArgumentOutOfRangeException(nameof(WeightDecay));
        if (MaxPages <= 0) throw new ArgumentOutOfRangeException(nameof(MaxPages));
        if (ImageSize <= 0 || ImageSize % DocOwlNetwork<float>.PatchSize != 0)
            throw new ArgumentException("ImageSize must be a positive multiple of 14.", nameof(ImageSize));
        if (VisionDim <= 0 || AbstractorDim <= 0 || DecoderDim <= 0 || VocabSize < 3)
            throw new ArgumentException("Widths must be positive and VocabSize must include BOS and EOS.");
        if (NumVisionLayers <= 0 || NumAbstractorLayers <= 0 || NumDecoderLayers <= 0)
            throw new ArgumentException("Each of the visual, abstractor and language stacks needs a positive layer count.");
        if (NumHeads <= 0 || DecoderDim % NumHeads != 0 || DecoderDim / NumHeads % 2 != 0)
            throw new ArgumentException("DecoderDim must give an even width per rotary attention head.", nameof(NumHeads));
        int regions = this is UReaderOptions { EnableShapeAdaptiveCropping: true } ? 2 : 1;
        int shortestPrefix = regions * (DocOwlNetwork<float>.QueryCount + 1);
        if (MaxSequenceLength < shortestPrefix + 2)
            throw new ArgumentException($"The context needs room for BOS, at least {shortestPrefix} visual tokens and a reply.", nameof(MaxSequenceLength));
        if (!(DropoutRate >= 0 && DropoutRate < 1)) throw new ArgumentOutOfRangeException(nameof(DropoutRate));
        if (ImageMean is not { Length: 3 } || ImageMean.Any(x => double.IsNaN(x) || double.IsInfinity(x)))
            throw new ArgumentException("ImageMean requires three finite values.", nameof(ImageMean));
        if (ImageStd is not { Length: 3 } || ImageStd.Any(x => !(x > 0) || double.IsInfinity(x)))
            throw new ArgumentException("ImageStd requires three positive finite values.", nameof(ImageStd));
    }
}
