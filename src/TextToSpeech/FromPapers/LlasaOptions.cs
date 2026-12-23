using AiDotNet.Tokenization.Interfaces;
using Newtonsoft.Json;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>Options for <see cref="Llasa{T}"/> (Ye et al. 2025, arXiv:2502.04128).</summary>
/// <remarks>
/// <para>
/// The paper fixes the recipe: a Llama decoder whose text vocabulary is extended by the 65,536 codes of the X-codec2 speech
/// tokenizer (one codebook, 50 tokens a second at 16 kHz), text on the left and speech on the right, the sequence cropped to
/// 2048 tokens, and a peak learning rate of 5e-5 with a cosine schedule to 10 %. The network sizes default to Llasa-1B, which
/// the paper builds on Llama 3.2 1B; the values are those of the configuration file published with Llasa-1B. Where neither
/// the paper nor that file states a value, the property says that the default is this library's own choice.
/// </para>
/// <para><b>For Beginners:</b> Llasa is a text language model that has learned extra "words", one per short sound. To speak,
/// it reads your sentence and writes sound-words, which an audio codec turns back into a waveform.</para>
/// </remarks>
public class LlasaOptions : TtsModelOptions
{
    /// <summary>The marker tokens between the text and speech parts, in their order after the text vocabulary.</summary>
    internal const int MarkerCount = 4;

    /// <summary>Creates the configuration of Llasa-1B.</summary>
    public LlasaOptions()
    {
        SampleRate = 16000;
        HopSize = 320;
        HiddenDim = 2048;
        NumDecoderLayers = 16;
        NumHeads = 32;
        DropoutRate = 0.0;
        LearningRate = 5e-5;
        WeightDecay = 0.0;
    }

    /// <summary>Copies another instance.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public LlasaOptions(LlasaOptions other) : base(other)
    {
        TextVocabularySize = other.TextVocabularySize;
        SpeechCodebookSize = other.SpeechCodebookSize;
        KeyValueHeads = other.KeyValueHeads;
        IntermediateSize = other.IntermediateSize;
        RmsEpsilon = other.RmsEpsilon;
        RopeTheta = other.RopeTheta;
        RopeScalingFactor = other.RopeScalingFactor;
        TieWordEmbeddings = other.TieWordEmbeddings;
        MaxSequenceLength = other.MaxSequenceLength;
        Temperature = other.Temperature;
        TopP = other.TopP;
        SamplingSeed = other.SamplingSeed;
        TrainingSteps = other.TrainingSteps;
        TextTokenizer = other.TextTokenizer;
        TextStartId = other.TextStartId;
        TextEndId = other.TextEndId;
        SpeechStartId = other.SpeechStartId;
        SpeechEndId = other.SpeechEndId;
        SpeechTokenOffset = other.SpeechTokenOffset;
        _vocabSize = other._vocabSize;
        TextPrefixIds = other.TextPrefixIds is null ? null : (int[])other.TextPrefixIds.Clone();
        SpeechPrefixIds = other.SpeechPrefixIds is null ? null : (int[])other.SpeechPrefixIds.Clone();
    }

    /// <summary>Gets or sets the size of the text tokenizer's vocabulary (Llama 3's 128,256 tokens; Llasa-1B's configuration
    /// lists 193,800 tokens in all, that is these, the speech codes and eight special tokens).</summary>
    public int TextVocabularySize { get; set; } = 128256;

    /// <summary>Gets or sets the number of speech codes, the X-codec2 codebook (paper §2.1: a single FSQ codebook of 65,536
    /// codes).</summary>
    public int SpeechCodebookSize { get; set; } = 65536;

    /// <summary>Gets or sets the whole vocabulary. By default it is the text tokens, the four markers and the speech codes,
    /// in that order; the released Llasa-1B has 193,800 tokens (eight markers, of which Llasa uses four).</summary>
    public override int VocabSize
    {
        get => _vocabSize ?? TextVocabularySize + MarkerCount + SpeechCodebookSize;
        set => _vocabSize = value;
    }

    private int? _vocabSize;

    /// <summary>Gets or sets the id of the marker that opens the text (the model card's <c>TEXT_UNDERSTANDING_START</c>;
    /// 128,258 in the released Llasa-1B). Null puts it right after the text vocabulary, this library's own order.</summary>
    public int? TextStartId { get; set; }

    /// <summary>Gets or sets the id of the marker that closes the text (<c>TEXT_UNDERSTANDING_END</c>; 128,259 in the released
    /// Llasa-1B). Null puts it after <see cref="TextStartId"/>'s default place.</summary>
    public int? TextEndId { get; set; }

    /// <summary>Gets or sets the id of the marker that opens the speech (<c>SPEECH_GENERATION_START</c>; 128,260 in the
    /// released Llasa-1B). Null puts it after <see cref="TextEndId"/>'s default place.</summary>
    public int? SpeechStartId { get; set; }

    /// <summary>Gets or sets the id of the marker that ends the speech (<c>SPEECH_GENERATION_END</c>; 128,261 in the released
    /// Llasa-1B). Null puts it after <see cref="SpeechStartId"/>'s default place.</summary>
    public int? SpeechEndId { get; set; }

    /// <summary>Gets or sets the id of speech code 0; code c is this id plus c (128,264 in the released Llasa-1B). Null puts
    /// the codes right after the four markers' default places.</summary>
    public int? SpeechTokenOffset { get; set; }

    /// <summary>Gets or sets token ids put before the text's opening marker, in training and synthesis; null for none.</summary>
    /// <remarks>The paper's sequence is the text and then the speech. The released checkpoint was prompted through Llama 3's
    /// chat template (the model card: a user turn "Convert the text to speech:" with the marked text, then an assistant
    /// turn that opens the speech); to use it, set this to the template's tokens before the text and
    /// <see cref="SpeechPrefixIds"/> to those between the text and the speech marker, as the text tokenizer encodes them.</remarks>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public int[]? TextPrefixIds { get; set; }

    /// <summary>Gets or sets token ids put between the text's closing marker and the speech's opening marker; null for none.
    /// See <see cref="TextPrefixIds"/>.</summary>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public int[]? SpeechPrefixIds { get; set; }

    internal int ResolvedTextStart => TextStartId ?? TextVocabularySize;
    internal int ResolvedTextEnd => TextEndId ?? TextVocabularySize + 1;
    internal int ResolvedSpeechStart => SpeechStartId ?? TextVocabularySize + 2;
    internal int ResolvedSpeechEnd => SpeechEndId ?? TextVocabularySize + 3;
    internal int ResolvedSpeechOffset => SpeechTokenOffset ?? TextVocabularySize + MarkerCount;

    /// <summary>Gets or sets the number of key-value heads of the grouped-query attention (Llama 3.2 1B: 8).</summary>
    public int KeyValueHeads { get; set; } = 8;

    /// <summary>Gets or sets the width of the SwiGLU feed-forward block (Llama 3.2 1B: 8192).</summary>
    public int IntermediateSize { get; set; } = 8192;

    /// <summary>Gets or sets the RMSNorm epsilon (Llama 3.2 1B: 1e-5).</summary>
    public double RmsEpsilon { get; set; } = 1e-5;

    /// <summary>Gets or sets the rotary embedding's base (Llama 3.2 1B: 500,000).</summary>
    public double RopeTheta { get; set; } = 500000;

    /// <summary>Gets or sets Llama 3's rotary scaling factor, 0 for none (Llama 3.2 1B: 32, with the low and high frequency
    /// factors 1 and 4 over 8,192 original positions).</summary>
    public double RopeScalingFactor { get; set; } = 32;

    /// <summary>Gets or sets whether the output head shares the token table (Llama 3.2 1B: yes).</summary>
    public bool TieWordEmbeddings { get; set; } = true;

    /// <summary>Gets or sets the longest sequence of text, markers and speech, in tokens (paper §3.2.1: 2048). Training crops
    /// to it, and generation stops there.</summary>
    public int MaxSequenceLength { get; set; } = 2048;

    /// <summary>Gets or sets the sampling temperature (the model card's example: 0.8).</summary>
    public double Temperature { get; set; } = 0.8;

    /// <summary>Gets or sets the nucleus (top-p) threshold; 1 keeps every code (the model card's example: 1).</summary>
    public double TopP { get; set; } = 1.0;

    /// <summary>Gets or sets the seed of the sampler and of the initial weights. The default, 0, is this library's own
    /// choice.</summary>
    public int SamplingSeed { get; set; }

    /// <summary>Gets or sets the length of the training run in optimizer steps, over which the cosine schedule runs.</summary>
    /// <remarks>The paper trains three epochs of its 250,000 hours and warms up over 3 % of one epoch, that is 1 % of the run;
    /// it doesn't give the step count. The default, 100,000, is this library's own choice.</remarks>
    public int TrainingSteps { get; set; } = 100000;

    /// <summary>Gets or sets the tokenizer that turns text into the ids of the text vocabulary (Llama 3's tokenizer for
    /// Llasa). Without it, synthesis takes token ids. It isn't saved with the model.</summary>
    [JsonIgnore]
    public ITokenizer? TextTokenizer { get; set; }

    /// <summary>Checks that the settings can work together.</summary>
    /// <exception cref="ArgumentException">Thrown when a setting is out of range or contradicts another one.</exception>
    public void Validate()
    {
        Positive(SampleRate, nameof(SampleRate));
        Positive(HopSize, nameof(HopSize));
        Positive(HiddenDim, nameof(HiddenDim));
        Positive(NumDecoderLayers, nameof(NumDecoderLayers));
        Positive(NumHeads, nameof(NumHeads));
        Positive(KeyValueHeads, nameof(KeyValueHeads));
        Positive(IntermediateSize, nameof(IntermediateSize));
        Positive(TextVocabularySize, nameof(TextVocabularySize));
        Positive(SpeechCodebookSize, nameof(SpeechCodebookSize));
        Positive(TrainingSteps, nameof(TrainingSteps));
        if (MaxSequenceLength < MarkerCount + 2)
            throw new ArgumentException($"{nameof(MaxSequenceLength)} must leave room for the markers, a text token and a speech code.");
        if (HiddenDim % NumHeads != 0 || (HiddenDim / NumHeads) % 2 != 0)
            throw new ArgumentException($"{nameof(HiddenDim)} ({HiddenDim}) must divide by {nameof(NumHeads)} ({NumHeads}) into heads of even width.");
        if (NumHeads % KeyValueHeads != 0)
            throw new ArgumentException($"{nameof(NumHeads)} ({NumHeads}) must divide by {nameof(KeyValueHeads)} ({KeyValueHeads}).");
        if ((long)TextVocabularySize + MarkerCount + SpeechCodebookSize > int.MaxValue)
            throw new ArgumentException("The vocabulary is too large.");
        CheckLayout();
        if (DropoutRate != 0.0)
            throw new ArgumentException($"{nameof(DropoutRate)} must be 0: Llama has no dropout.");
        if (!(RmsEpsilon > 0) || double.IsInfinity(RmsEpsilon)) throw new ArgumentException($"{nameof(RmsEpsilon)} must be a positive number.");
        if (!(RopeTheta > 0) || double.IsInfinity(RopeTheta)) throw new ArgumentException($"{nameof(RopeTheta)} must be a positive number.");
        if (!(RopeScalingFactor == 0 || RopeScalingFactor >= 1) || double.IsInfinity(RopeScalingFactor))
            throw new ArgumentException($"{nameof(RopeScalingFactor)} must be 0 (none) or at least 1.");
        if (!(Temperature > 0) || double.IsInfinity(Temperature)) throw new ArgumentException($"{nameof(Temperature)} must be a positive number.");
        if (!(TopP > 0 && TopP <= 1)) throw new ArgumentException($"{nameof(TopP)} must be above 0 and at most 1.");
        if (!(LearningRate > 0) || double.IsInfinity(LearningRate)) throw new ArgumentException($"{nameof(LearningRate)} must be a positive number.");
        if (!(WeightDecay >= 0) || double.IsInfinity(WeightDecay)) throw new ArgumentException($"{nameof(WeightDecay)} must be a finite number of at least 0.");
    }

    // Text tokens, markers and speech codes must each lie in the vocabulary and not overlap.
    private void CheckLayout()
    {
        long offset = ResolvedSpeechOffset, end = offset + SpeechCodebookSize;
        if (offset < 0 || end > VocabSize)
            throw new ArgumentException($"The speech codes [{offset}, {end}) don't fit in the {VocabSize} tokens of {nameof(VocabSize)}.");
        if (offset < TextVocabularySize)
            throw new ArgumentException($"The speech codes start at {offset}, inside the {TextVocabularySize} text tokens.");
        var markers = new[] { ResolvedTextStart, ResolvedTextEnd, ResolvedSpeechStart, ResolvedSpeechEnd };
        if (markers.Distinct().Count() != markers.Length)
            throw new ArgumentException("The four markers need four different ids.");
        foreach (int id in (TextPrefixIds ?? Array.Empty<int>()).Concat(SpeechPrefixIds ?? Array.Empty<int>()))
            if (id < 0 || id >= VocabSize || (id >= offset && id < end))
                throw new ArgumentException($"Prompt token {id} must lie in the vocabulary ({VocabSize}) outside the speech codes.");
        foreach (int id in markers)
            if (id < TextVocabularySize || id >= VocabSize || (id >= offset && id < end))
                throw new ArgumentException(
                    $"Marker id {id} must lie in the vocabulary ({VocabSize}) outside the text tokens and the speech codes.");
    }

    private static void Positive(int value, string name)
    {
        if (value < 1) throw new ArgumentException($"{name} must be at least 1, got {value}.");
    }
}
