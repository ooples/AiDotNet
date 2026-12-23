using Newtonsoft.Json;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>Options for <see cref="VoiceCraft{T}"/> (Peng et al. 2024, arXiv:2403.16973).</summary>
/// <remarks>
/// <para>
/// The defaults are the paper's 830M model (§5.1, Table 9, Appendix C): 16 Transformer layers of width 2048 and feed-forward
/// width 8192 over Encodec codes (4 codebooks of 2048 codes, 50 frames a second at 16 kHz), codebook weights (5, 1, 0.5, 0.1),
/// one to three masked spans of 1 to 600 frames, ScaledAdam with the Eden schedule, and nucleus sampling with p = 0.8. Where
/// the paper doesn't state a value, the property says that the default is this library's own choice.
/// </para>
/// <para><b>For Beginners:</b> VoiceCraft writes the codes of an audio codec. To speak a sentence in someone's voice it
/// continues a short recording of them; to edit a recording it rewrites only the parts whose words change.</para>
/// </remarks>
public class VoiceCraftOptions : TtsModelOptions
{
    /// <summary>Creates the paper's configuration.</summary>
    public VoiceCraftOptions()
    {
        SampleRate = 16000;
        HopSize = 320;
        HiddenDim = 2048;
        NumDecoderLayers = 16;
        NumHeads = 16;
        VocabSize = 100;
        DropoutRate = 0.0;
        LearningRate = 0.05;
        WeightDecay = 0.0;
    }

    /// <summary>Copies another instance.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public VoiceCraftOptions(VoiceCraftOptions other) : base(other)
    {
        FeedForwardDim = other.FeedForwardDim;
        HeadHiddenDim = other.HeadHiddenDim;
        Codebooks = other.Codebooks;
        CodebookSize = other.CodebookSize;
        CodebookWeights = (double[])other.CodebookWeights.Clone();
        SpanCountMean = other.SpanCountMean;
        MinSpans = other.MinSpans;
        MaxSpans = other.MaxSpans;
        MaxSpanFrames = other.MaxSpanFrames;
        Temperature = other.Temperature;
        TopP = other.TopP;
        RepetitionPenalty = other.RepetitionPenalty;
        SpeechCandidates = other.SpeechCandidates;
        EditMargins = (double[])other.EditMargins.Clone();
        EditDiscardLongest = other.EditDiscardLongest;
        MaxGeneratedFrames = other.MaxGeneratedFrames;
        EdenStepConstant = other.EdenStepConstant;
        EdenEpochConstant = other.EdenEpochConstant;
        EdenWarmupStart = other.EdenWarmupStart;
        EdenWarmupSteps = other.EdenWarmupSteps;
        StepsPerPseudoEpoch = other.StepsPerPseudoEpoch;
        SamplingSeed = other.SamplingSeed;
        TextSymbols = other.TextSymbols is null ? null : (string[])other.TextSymbols.Clone();
        TextPhonemizer = other.TextPhonemizer;
    }

    /// <summary>Gets or sets the Transformer's attention heads.</summary>
    /// <remarks>The paper states 12 heads, which don't divide its width of 2048. The default, 16 (heads of width 128), is
    /// this library's own choice.</remarks>
    public override int NumHeads { get => base.NumHeads; set => base.NumHeads = value; }

    /// <summary>Gets or sets the feed-forward width (§5.1: 8192).</summary>
    public int FeedForwardDim { get; set; } = 8192;

    /// <summary>Gets or sets the width of the hidden layer of each codebook's two-layer MLP head (§5.1 gives two layers, not
    /// their width). 0, the default, uses <see cref="TtsModelOptions.HiddenDim"/>; that is this library's own choice.</summary>
    public int HeadHiddenDim { get; set; }

    /// <summary>Gets or sets K, the codec's codebooks (§5.1: 4).</summary>
    public int Codebooks { get; set; } = 4;

    /// <summary>Gets or sets the codes per codebook (§5.1: 2048).</summary>
    public int CodebookSize { get; set; } = 2048;

    /// <summary>Gets or sets α, the weight of each codebook's loss (§5.1: 5, 1, 0.5, 0.1).</summary>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public double[] CodebookWeights { get; set; } = { 5, 1, 0.5, 0.1 };

    /// <summary>Gets or sets λ of the Poisson distribution of the number of masked spans (§5.1: 1).</summary>
    public double SpanCountMean { get; set; } = 1.0;

    /// <summary>Gets or sets the fewest masked spans in training (§5.1: 1).</summary>
    public int MinSpans { get; set; } = 1;

    /// <summary>Gets or sets the most masked spans in training, and the mask tokens the model has (§5.1: 3).</summary>
    public int MaxSpans { get; set; } = 3;

    /// <summary>Gets or sets the longest masked span in frames (§5.1: Uniform(1, 600), 12 seconds).</summary>
    public int MaxSpanFrames { get; set; } = 600;

    /// <summary>Gets or sets the sampling temperature (§5.1: 1).</summary>
    public double Temperature { get; set; } = 1.0;

    /// <summary>Gets or sets the nucleus threshold (§5.1: 0.8).</summary>
    public double TopP { get; set; } = 0.8;

    /// <summary>Gets or sets how strongly speech synthesis lowers the probability of a code its codebook has just repeated.
    /// </summary>
    /// <remarks>§5.1 reduces that probability "in proportion to how many times that token was consecutively generated"
    /// without the exact form. Here a code repeated n times in a row has its probability divided by 1 + this value · n,
    /// then the distribution is renormalized; 0 switches it off. The default, 1, is this library's own choice.</remarks>
    public double RepetitionPenalty { get; set; } = 1.0;

    /// <summary>Gets or sets how many utterances speech synthesis samples, keeping the shortest (§5.1: 5).</summary>
    public int SpeechCandidates { get; set; } = 5;

    /// <summary>Gets or sets the margins in seconds by which editing widens each span on both sides, one run each (§5.1:
    /// 0.05 to 0.14 in steps of 0.01).</summary>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public double[] EditMargins { get; set; } = { 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14 };

    /// <summary>Gets or sets how many of the longest edits are discarded before one of the rest is picked at random (§5.1: 4).
    /// </summary>
    public int EditDiscardLongest { get; set; } = 4;

    /// <summary>Gets or sets the most frames one generated span may have. The paper doesn't set one; the default, 1500
    /// (30 seconds), is this library's own choice.</summary>
    public int MaxGeneratedFrames { get; set; } = 1500;

    /// <summary>Gets or sets the Eden schedule's step constant (Appendix C: 3000).</summary>
    public double EdenStepConstant { get; set; } = 3000;

    /// <summary>Gets or sets the Eden schedule's epoch constant (Appendix C: 4).</summary>
    public double EdenEpochConstant { get; set; } = 4;

    /// <summary>Gets or sets the factor the warmup starts from (Appendix C: 0.5).</summary>
    public double EdenWarmupStart { get; set; } = 0.5;

    /// <summary>Gets or sets the warmup steps (Appendix C: 500).</summary>
    public int EdenWarmupSteps { get; set; } = 500;

    /// <summary>Gets or sets the steps of a pseudo-epoch, which the schedule counts as epochs (Appendix C: 3000).</summary>
    public int StepsPerPseudoEpoch { get; set; } = 3000;

    /// <summary>Gets or sets the seed of the sampler, the training spans and the initial weights. The default, 0, is this
    /// library's own choice.</summary>
    public int SamplingSeed { get; set; }

    /// <summary>Gets or sets the phones, in id order. The paper phonemizes with the IPA phone set of Bernard and Titeux (2021)
    /// and doesn't list it; without symbols, synthesis takes phone ids.</summary>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public string[]? TextSymbols { get; set; }

    /// <summary>Gets or sets the function that turns text into phones separated by spaces. It isn't saved with the model.</summary>
    [JsonIgnore]
    public Func<string, string>? TextPhonemizer { get; set; }

    /// <summary>The width of a head's hidden layer.</summary>
    internal int ResolvedHeadHiddenDim => HeadHiddenDim > 0 ? HeadHiddenDim : HiddenDim;

    /// <summary>Checks that the settings can work together.</summary>
    /// <exception cref="ArgumentException">Thrown when a setting is out of range or contradicts another one.</exception>
    public void Validate()
    {
        Positive(SampleRate, nameof(SampleRate));
        Positive(HopSize, nameof(HopSize));
        Positive(HiddenDim, nameof(HiddenDim));
        Positive(NumDecoderLayers, nameof(NumDecoderLayers));
        Positive(NumHeads, nameof(NumHeads));
        Positive(FeedForwardDim, nameof(FeedForwardDim));
        Positive(VocabSize, nameof(VocabSize));
        Positive(MaxTextLength, nameof(MaxTextLength));
        Positive(Codebooks, nameof(Codebooks));
        Positive(CodebookSize, nameof(CodebookSize));
        Positive(MinSpans, nameof(MinSpans));
        Positive(MaxSpanFrames, nameof(MaxSpanFrames));
        Positive(SpeechCandidates, nameof(SpeechCandidates));
        Positive(MaxGeneratedFrames, nameof(MaxGeneratedFrames));
        Positive(StepsPerPseudoEpoch, nameof(StepsPerPseudoEpoch));
        if (HeadHiddenDim < 0) throw new ArgumentException($"{nameof(HeadHiddenDim)} must be 0 (the model width) or positive.");
        if (HiddenDim % NumHeads != 0)
            throw new ArgumentException($"{nameof(HiddenDim)} ({HiddenDim}) must divide by {nameof(NumHeads)} ({NumHeads}).");
        if (HiddenDim % 2 != 0) throw new ArgumentException($"{nameof(HiddenDim)} must be even for the sinusoidal positions.");
        if (MaxSpans < MinSpans) throw new ArgumentException($"{nameof(MaxSpans)} must be at least {nameof(MinSpans)}.");
        if (CodebookWeights is null || CodebookWeights.Length != Codebooks || CodebookWeights.Any(w => !(w >= 0) || double.IsInfinity(w))
            || CodebookWeights.Sum() <= 0)
            throw new ArgumentException($"{nameof(CodebookWeights)} needs one finite weight of at least 0 per codebook, not all 0.");
        if (EditMargins is null || EditMargins.Length == 0 || EditMargins.Any(m => !(m >= 0) || double.IsInfinity(m)))
            throw new ArgumentException($"{nameof(EditMargins)} needs at least one finite margin of at least 0.");
        if (EditDiscardLongest < 0 || EditDiscardLongest >= EditMargins.Length)
            throw new ArgumentException($"{nameof(EditDiscardLongest)} must leave at least one of the {EditMargins.Length} edits.");
        if (DropoutRate != 0.0) throw new ArgumentException($"{nameof(DropoutRate)} must be 0: the paper uses no dropout.");
        if (!(SpanCountMean > 0) || double.IsInfinity(SpanCountMean)) throw new ArgumentException($"{nameof(SpanCountMean)} must be a positive number.");
        if (!(Temperature > 0) || double.IsInfinity(Temperature)) throw new ArgumentException($"{nameof(Temperature)} must be a positive number.");
        if (!(TopP > 0 && TopP <= 1)) throw new ArgumentException($"{nameof(TopP)} must be above 0 and at most 1.");
        if (!(RepetitionPenalty >= 0) || double.IsInfinity(RepetitionPenalty))
            throw new ArgumentException($"{nameof(RepetitionPenalty)} must be a finite number of at least 0.");
        if (!(EdenStepConstant > 0) || !(EdenEpochConstant > 0) || double.IsInfinity(EdenStepConstant) || double.IsInfinity(EdenEpochConstant))
            throw new ArgumentException("The Eden constants must be positive numbers.");
        if (!(EdenWarmupStart > 0 && EdenWarmupStart <= 1)) throw new ArgumentException($"{nameof(EdenWarmupStart)} must be above 0 and at most 1.");
        if (EdenWarmupSteps < 0) throw new ArgumentException($"{nameof(EdenWarmupSteps)} must be at least 0.");
        if (!(LearningRate > 0) || double.IsInfinity(LearningRate)) throw new ArgumentException($"{nameof(LearningRate)} must be a positive number.");
        if (!(WeightDecay >= 0) || double.IsInfinity(WeightDecay)) throw new ArgumentException($"{nameof(WeightDecay)} must be a finite number of at least 0.");
        if (TextSymbols is not null)
        {
            if (TextSymbols.Length != VocabSize)
                throw new ArgumentException($"{nameof(TextSymbols)} has {TextSymbols.Length} entries but {nameof(VocabSize)} is {VocabSize}.");
            if (TextSymbols.Any(string.IsNullOrWhiteSpace) || TextSymbols.Distinct(StringComparer.Ordinal).Count() != TextSymbols.Length)
                throw new ArgumentException($"{nameof(TextSymbols)} must not contain empty or repeated entries.");
        }
    }

    /// <summary>The Eden learning rate at a step (Appendix C), before the base rate:
    /// ((t² + S²)/S²)^−¼ · ((e² + E²)/E²)^−¼ · warmup(t), with e the pseudo-epoch of t.</summary>
    internal double EdenFactor(int step)
    {
        double t = step, e = step / StepsPerPseudoEpoch;
        double s2 = EdenStepConstant * EdenStepConstant, e2 = EdenEpochConstant * EdenEpochConstant;
        double warmup = EdenWarmupSteps == 0 || step >= EdenWarmupSteps
            ? 1.0 : EdenWarmupStart + (1.0 - EdenWarmupStart) * step / EdenWarmupSteps;
        return Math.Pow((t * t + s2) / s2, -0.25) * Math.Pow((e * e + e2) / e2, -0.25) * warmup;
    }

    private static void Positive(int value, string name)
    {
        if (value < 1) throw new ArgumentException($"{name} must be at least 1, got {value}.");
    }
}
