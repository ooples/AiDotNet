using AiDotNet.Audio.Foundations;
using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.SpeechRecognition.ConformerFamily;

/// <summary>Options for ConvTransformer.</summary>
/// <remarks>
/// <para>The defaults are the canonical model of section 3.1: width 1024, 10 encoder and 10 decoder Transformer blocks, 16 heads.</para>
/// <para><b>For Beginners:</b> These options set the size of the encoder and decoder, the feature front end and
/// the training augmentation.</para>
/// </remarks>
public class ConvTransformerOptions : ModelOptions, AiDotNet.Models.ISavedOptionsUpgrade
{
    /// <summary>Initializes a new instance with default values.</summary>
    public ConvTransformerOptions() { }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public ConvTransformerOptions(ConvTransformerOptions other)
        : base(other)
    {
        SampleRate = other.SampleRate;
        MaxAudioLengthSeconds = other.MaxAudioLengthSeconds;
        EncoderDim = other.EncoderDim;
        NumEncoderLayers = other.NumEncoderLayers;
        NumAttentionHeads = other.NumAttentionHeads;
        FeedForwardMultiplier = other.FeedForwardMultiplier;
        RopeTheta = other.RopeTheta;
        NumDecoderLayers = other.NumDecoderLayers;
        DecoderEmbeddingDim = other.DecoderEmbeddingDim;
        NumMels = other.NumMels;
        MaxTextLength = other.MaxTextLength;
        FrequencyMasks = other.FrequencyMasks;
        FrequencyMaskWidth = other.FrequencyMaskWidth;
        TimeMasks = other.TimeMasks;
        TimeMaskRatio = other.TimeMaskRatio;
        _vocabSize = other._vocabSize;
        _startToken = other._startToken;
        _endToken = other._endToken;
        Vocabulary = (string[])other.Vocabulary.Clone();
        Language = other.Language;
        ModelPath = other.ModelPath;
        OnnxOptions = new OnnxModelOptions(other.OnnxOptions);
    }

    /// <summary>Audio sample rate in Hz.</summary>
    public int SampleRate { get; set; } = 16000;

    /// <summary>Longest audio a transcription covers, in seconds; longer input is truncated.</summary>
    public int MaxAudioLengthSeconds { get; set; } = 30;


    /// <summary>Log-mel bins (section 3.1: 80-dimensional log mel-filterbank coefficients).</summary>
    public int NumMels { get; set; } = 80;

    /// <summary>Transformer width.</summary>
    public int EncoderDim { get; set; } = 1024;

    /// <summary>Conformer blocks.</summary>
    public int NumEncoderLayers { get; set; } = 10;

    /// <summary>Attention heads per block.</summary>
    public int NumAttentionHeads { get; set; } = 16;

    /// <summary>Expansion of each feed-forward network: 2048 ReLU units at width 1024.</summary>
    public int FeedForwardMultiplier { get; set; } = 2;


    /// <summary>Rotary base of the attention; zero, since the convolutional context replaces positional encodings (section 2.2).</summary>
    public double RopeTheta { get; set; } = 0.0;

    /// <summary>Decoder layers (Table 1).</summary>
    public int NumDecoderLayers { get; set; } = 10;

    /// <summary>Width of the decoder's token embedding (section 3.1: 512).</summary>
    public int DecoderEmbeddingDim { get; set; } = 512;

    /// <summary>Most tokens a transcription decodes.</summary>
    public int MaxTextLength { get; set; } = 194;

    /// <summary>SpecAugment frequency masks; Moonshine reads the waveform and trains without them.</summary>
    public int FrequencyMasks { get; set; } = 0;

    /// <summary>Largest frequency mask, in mel bins (section 3.1: F = 27).</summary>
    public int FrequencyMaskWidth { get; set; } = 27;

    /// <summary>SpecAugment time masks; none in the paper.</summary>
    public int TimeMasks { get; set; } = 0;

    /// <summary>Largest time mask as a fraction of the utterance (section 3.1: pS = 0.05).</summary>
    public double TimeMaskRatio { get; set; } = 0.05;

    /// <summary>Output vocabulary. The paper (section 3.1) uses 5,000 unigram subword units.</summary>
    /// <remarks>The length of <see cref="Vocabulary"/> unless set, so the network has one output for every token it can write.
    /// Set it only to train on token ids whose texts the list does not hold.</remarks>
    public int VocabSize
    {
        get => _vocabSize ?? Vocabulary.Length;
        set => _vocabSize = value;
    }

    private int? _vocabSize;

    /// <summary>The token that starts the decoder's input.</summary>
    /// <remarks>Unless set: the <c>&lt;s&gt;</c> of <see cref="Vocabulary"/>, or the blank if it has none. With a
    /// <see cref="VocabSize"/> of another length, the last token.</remarks>
    public int StartToken
    {
        get => _startToken ?? ConformerAsrConfiguration.SentenceStart(VocabSize, Vocabulary);
        set => _startToken = value;
    }

    /// <summary>The token that ends a transcript.</summary>
    /// <remarks>Unless set: the <c>&lt;/s&gt;</c> of <see cref="Vocabulary"/>, or the blank if it has none. With a
    /// <see cref="VocabSize"/> of another length, the last token.</remarks>
    public int EndToken
    {
        get => _endToken ?? ConformerAsrConfiguration.SentenceEnd(VocabSize, Vocabulary);
        set => _endToken = value;
    }

    private int? _startToken, _endToken;

    /// <inheritdoc/>
    void AiDotNet.Models.ISavedOptionsUpgrade.UpgradeSaved(ICollection<string> savedNames)
    {
        // Files from before these options existed were trained with the last token as both.
        if (!savedNames.Contains(nameof(EndToken))) StartToken = EndToken = VocabSize - 1;
    }

    /// <summary>The text of each token; tokens past the list decode as Unicode code points, and tokens in angle brackets
    /// decode to nothing.</summary>
    public string[] Vocabulary { get; set; } = { "<blank>", "<pad>", "<s>", "</s>", "<unk>", "|", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "'", " " };

    /// <summary>Language reported for transcriptions.</summary>
    public string Language { get; set; } = "en";

    /// <summary>Path to an exported ONNX model, when one is used.</summary>
    public string? ModelPath { get; set; }

    /// <summary>ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    internal ConformerAsrConfiguration ToConfiguration() => new()
    {
        SampleRate = SampleRate, NumMels = NumMels, EncoderDim = EncoderDim, NumEncoderLayers = NumEncoderLayers,
        NumAttentionHeads = NumAttentionHeads, FeedForwardMultiplier = FeedForwardMultiplier, RopeTheta = RopeTheta,
        Block = ConformerAsrBlock.Transformer, Decoder = ConformerAsrDecoder.Attention, Subsampling = ConformerAsrSubsampling.VggBlocks, NoPositions = true, AttentionDecoderLayers = NumDecoderLayers, AttentionDecoderFeedForward = EncoderDim * FeedForwardMultiplier, DecoderContextConvolutions = 3, DecoderEmbeddingDim = DecoderEmbeddingDim, CtcWeight = 0, LabelSmoothing = 0, FrequencyMasks = FrequencyMasks, FrequencyMaskWidth = FrequencyMaskWidth, TimeMasks = TimeMasks, TimeMaskRatio = TimeMaskRatio,
        VocabSize = VocabSize,
        DecoderStartToken = StartToken,
        DecoderEndToken = EndToken,
    };
}
