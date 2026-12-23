using AiDotNet.Tokenization.Interfaces;
using Newtonsoft.Json;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>Options for <see cref="SpiritLM{T}"/> (Nguyen et al. 2024, arXiv:2402.05755), the Base model.</summary>
/// <remarks>
/// <para>
/// The paper continues the pre-training of Llama 2 7B on text, on speech written as 501 HuBERT units (25 a second,
/// repeated units merged) and on both interleaved at the word level, with two new modality tokens. The network sizes are
/// Llama 2 7B's (Touvron et al. 2023: width 4096, 32 layers and heads, a feed-forward block of 2/3 · 4 · 4096 rounded up to a
/// multiple of 256), with the rotary base raised to 100,000 (Appendix A). Where the paper doesn't state a value, the
/// property says that the default is this library's own choice.
/// </para>
/// <para><b>For Beginners:</b> SPIRIT LM is a text language model that has also learned to read and write speech as a stream
/// of sound units. For text-to-speech it reads "[TEXT] your sentence [SPEECH]" and continues with units, which a unit
/// vocoder turns into audio.</para>
/// </remarks>
public class SpiritLMOptions : TtsModelOptions
{
    /// <summary>The modality tokens [SPEECH] and [TEXT], in this order after the text vocabulary.</summary>
    internal const int MarkerCount = 2;

    /// <summary>Creates the paper's configuration.</summary>
    public SpiritLMOptions()
    {
        SampleRate = 16000;
        HopSize = 640;
        HiddenDim = 4096;
        NumDecoderLayers = 32;
        NumHeads = 32;
        DropoutRate = 0.0;
        LearningRate = 3e-5;
        WeightDecay = 0.0;
    }

    /// <summary>Copies another instance.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public SpiritLMOptions(SpiritLMOptions other) : base(other)
    {
        TextVocabularySize = other.TextVocabularySize;
        UnitCount = other.UnitCount;
        IntermediateSize = other.IntermediateSize;
        RmsEpsilon = other.RmsEpsilon;
        RopeTheta = other.RopeTheta;
        MaxSequenceLength = other.MaxSequenceLength;
        TextSpanWords = (int[])other.TextSpanWords.Clone();
        SpeechSpanWords = (int[])other.SpeechSpanWords.Clone();
        Temperature = other.Temperature;
        TopP = other.TopP;
        MaxNewTokens = other.MaxNewTokens;
        SamplingSeed = other.SamplingSeed;
        TextTokenizer = other.TextTokenizer;
    }

    /// <summary>Gets or sets the size of the text tokenizer's vocabulary (Llama 2's 32,000 tokens).</summary>
    public int TextVocabularySize { get; set; } = 32000;

    /// <summary>Gets or sets the number of HuBERT units (§3.1: 501).</summary>
    public int UnitCount { get; set; } = 501;

    /// <summary>Gets the whole vocabulary: the text tokens, then [SPEECH] and [TEXT], then the units. Setting it changes
    /// <see cref="TextVocabularySize"/>.</summary>
    /// <remarks>The order of the new tokens is this library's own choice; the paper only says they are appended.</remarks>
    [JsonIgnore]
    public override int VocabSize
    {
        get => TextVocabularySize + MarkerCount + UnitCount;
        set => TextVocabularySize = value - MarkerCount - UnitCount;
    }

    /// <summary>Gets or sets the width of the SwiGLU feed-forward block (Llama 2 7B: 11,008).</summary>
    public int IntermediateSize { get; set; } = 11008;

    /// <summary>Gets or sets the RMSNorm epsilon. The paper doesn't state it; 1e-5 is this library's own choice.</summary>
    public double RmsEpsilon { get; set; } = 1e-5;

    /// <summary>Gets or sets the rotary embedding's base (Appendix A: raised from 10,000 to 100,000).</summary>
    public double RopeTheta { get; set; } = 100000;

    /// <summary>Gets or sets the training sequence length in tokens (Appendix A: 4k).</summary>
    public int MaxSequenceLength { get; set; } = 4096;

    /// <summary>Gets or sets the smallest and largest number of words of an interleaved text span (Appendix A: 10 to 30).</summary>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public int[] TextSpanWords { get; set; } = { 10, 30 };

    /// <summary>Gets or sets the smallest and largest number of words of an interleaved speech span (Appendix A: 5 to 15).</summary>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public int[] SpeechSpanWords { get; set; } = { 5, 15 };

    /// <summary>Gets or sets the sampling temperature (Appendix D: 0.8).</summary>
    public double Temperature { get; set; } = 0.8;

    /// <summary>Gets or sets the nucleus (top-p) threshold (Appendix D: 0.95).</summary>
    public double TopP { get; set; } = 0.95;

    /// <summary>Gets or sets the most units one synthesis writes (Appendix D: 200 new tokens for text to speech).</summary>
    public int MaxNewTokens { get; set; } = 200;

    /// <summary>Gets or sets the seed of the sampler, of the span draws and of the initial weights. The default, 0, is this
    /// library's own choice.</summary>
    public int SamplingSeed { get; set; }

    /// <summary>Gets or sets the tokenizer that turns text into the ids of the text vocabulary (Llama 2's tokenizer). Without
    /// it, synthesis takes token ids. It isn't saved with the model.</summary>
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
        Positive(IntermediateSize, nameof(IntermediateSize));
        Positive(TextVocabularySize, nameof(TextVocabularySize));
        Positive(UnitCount, nameof(UnitCount));
        Positive(MaxNewTokens, nameof(MaxNewTokens));
        if (MaxSequenceLength < MarkerCount + 2)
            throw new ArgumentException($"{nameof(MaxSequenceLength)} must leave room for the markers, a text token and a unit.");
        if (HiddenDim % NumHeads != 0 || (HiddenDim / NumHeads) % 2 != 0)
            throw new ArgumentException($"{nameof(HiddenDim)} ({HiddenDim}) must divide by {nameof(NumHeads)} ({NumHeads}) into heads of even width.");
        if ((long)TextVocabularySize + MarkerCount + UnitCount > int.MaxValue)
            throw new ArgumentException("The vocabulary is too large.");
        Range(TextSpanWords, nameof(TextSpanWords));
        Range(SpeechSpanWords, nameof(SpeechSpanWords));
        if (DropoutRate != 0.0)
            throw new ArgumentException($"{nameof(DropoutRate)} must be 0: Llama 2 has no dropout.");
        if (!(RmsEpsilon > 0) || double.IsInfinity(RmsEpsilon)) throw new ArgumentException($"{nameof(RmsEpsilon)} must be a positive number.");
        if (!(RopeTheta > 0) || double.IsInfinity(RopeTheta)) throw new ArgumentException($"{nameof(RopeTheta)} must be a positive number.");
        if (!(Temperature > 0) || double.IsInfinity(Temperature)) throw new ArgumentException($"{nameof(Temperature)} must be a positive number.");
        if (!(TopP > 0 && TopP <= 1)) throw new ArgumentException($"{nameof(TopP)} must be above 0 and at most 1.");
        if (!(LearningRate > 0) || double.IsInfinity(LearningRate)) throw new ArgumentException($"{nameof(LearningRate)} must be a positive number.");
        if (!(WeightDecay >= 0) || double.IsInfinity(WeightDecay)) throw new ArgumentException($"{nameof(WeightDecay)} must be a finite number of at least 0.");
    }

    private static void Range(int[] range, string name)
    {
        if (range is null || range.Length != 2 || range[0] < 1 || range[1] < range[0])
            throw new ArgumentException($"{name} must be two word counts, the smallest at least 1 and not above the largest.");
    }

    private static void Positive(int value, string name)
    {
        if (value < 1) throw new ArgumentException($"{name} must be at least 1, got {value}.");
    }
}
