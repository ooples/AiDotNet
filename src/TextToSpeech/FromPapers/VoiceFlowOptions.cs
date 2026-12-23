using Newtonsoft.Json;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>Options for <see cref="VoiceFlow{T}"/> (Guo et al. 2023, arXiv:2309.05027).</summary>
/// <remarks>
/// <para>
/// The paper gives the objective, the sampler, the rectification step and the audio setup (16 kHz, 12.5 ms frame shift,
/// 50 ms frame length, 80 mel bins). Its network is "exactly the same model architecture" as Grad-TTS (Popov et al. 2021,
/// arXiv:2105.06337), so the network sizes and the training recipe default to Grad-TTS's. Where neither paper states a
/// value, the property says that the default is this library's own choice.
/// </para>
/// <para><b>For Beginners:</b> the defaults follow the paper. The settings you are most likely to change are
/// <see cref="SamplingSteps"/> (fewer is faster, more is more accurate) and <see cref="TextSymbols"/> (the sounds your
/// training data uses).</para>
/// </remarks>
public class VoiceFlowOptions : TtsModelOptions
{
    /// <summary>Creates the paper's configuration.</summary>
    public VoiceFlowOptions()
    {
        SampleRate = 16000;
        HopSize = 200;
        FftSize = 1024;
        MelChannels = 80;
        HiddenDim = 192;
        NumEncoderLayers = 6;
        NumHeads = 2;
        VocabSize = 100;
        DropoutRate = 0.1;
        LearningRate = 1e-4;
        WeightDecay = 0.0;
    }

    /// <summary>Copies another instance.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public VoiceFlowOptions(VoiceFlowOptions other) : base(other)
    {
        WindowSize = other.WindowSize;
        EstimatorChannels = other.EstimatorChannels;
        EstimatorMultipliers = (int[])other.EstimatorMultipliers.Clone();
        TimeScale = other.TimeScale;
        FeedForwardChannels = other.FeedForwardChannels;
        KernelSize = other.KernelSize;
        RelativeWindow = other.RelativeWindow;
        PrenetLayers = other.PrenetLayers;
        PrenetKernelSize = other.PrenetKernelSize;
        PrenetDropout = other.PrenetDropout;
        DurationPredictorChannels = other.DurationPredictorChannels;
        Sigma = other.Sigma;
        SamplingSteps = other.SamplingSteps;
        SegmentFrames = other.SegmentFrames;
        LengthScale = other.LengthScale;
        NumSpeakers = other.NumSpeakers;
        RectificationStartStep = other.RectificationStartStep;
        RectificationSamplingSteps = other.RectificationSamplingSteps;
        SamplingSeed = other.SamplingSeed;
        TextSymbols = other.TextSymbols is null ? null : (string[])other.TextSymbols.Clone();
        TextPhonemizer = other.TextPhonemizer;
    }

    /// <summary>Gets or sets the U-Net's resolutions, kept in step with <see cref="EstimatorMultipliers"/>: a larger value
    /// doubles the last multiplier for every added level.</summary>
    [JsonIgnore]
    public override int NumDecoderLayers
    {
        get => EstimatorMultipliers.Length;
        set
        {
            if (value < 1 || value > 8)
                throw new ArgumentOutOfRangeException(nameof(value), "The U-Net supports one to eight resolutions.");
            var levels = new int[value];
            for (int i = 0; i < value; i++)
                levels[i] = i < EstimatorMultipliers.Length ? EstimatorMultipliers[i] : i == 0 ? 1 : checked(2 * levels[i - 1]);
            EstimatorMultipliers = levels;
        }
    }

    /// <summary>Gets or sets the analysis window in samples (800: the paper's 50 ms at 16 kHz). The FFT size, 1024, is this
    /// library's own choice: the next power of two.</summary>
    public int WindowSize { get; set; } = 800;

    /// <summary>Gets or sets the vector-field U-Net's base width (Grad-TTS: 64).</summary>
    public int EstimatorChannels { get; set; } = 64;

    /// <summary>Gets or sets the U-Net's width multiplier at each resolution (Grad-TTS: 1, 2, 4, that is two down- and
    /// up-samplings, as the paper's footnote 2 says).</summary>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public int[] EstimatorMultipliers { get; set; } = { 1, 2, 4 };

    /// <summary>Gets or sets the factor on the flow time before its sinusoidal embedding (Grad-TTS: 1000).</summary>
    public double TimeScale { get; set; } = 1000.0;

    /// <summary>Gets or sets the text encoder's feed-forward width (Grad-TTS: 768).</summary>
    public int FeedForwardChannels { get; set; } = 768;

    /// <summary>Gets or sets the kernel of the feed-forward convolutions and the duration predictor (Grad-TTS: 3).</summary>
    public int KernelSize { get; set; } = 3;

    /// <summary>Gets or sets the largest relative position the encoder's attention distinguishes (Grad-TTS: 4).</summary>
    public int RelativeWindow { get; set; } = 4;

    /// <summary>Gets or sets the number of pre-net convolutions (Grad-TTS: 3).</summary>
    public int PrenetLayers { get; set; } = 3;

    /// <summary>Gets or sets the pre-net's kernel (Grad-TTS: 5).</summary>
    public int PrenetKernelSize { get; set; } = 5;

    /// <summary>Gets or sets the pre-net's dropout (Grad-TTS: 0.5).</summary>
    public double PrenetDropout { get; set; } = 0.5;

    /// <summary>Gets or sets the duration predictor's width (Grad-TTS: 256).</summary>
    public int DurationPredictorChannels { get; set; } = 256;

    /// <summary>Gets or sets σ, the standard deviation of the conditional path N(t x₁ + (1 − t) x₀, σ² I) of Eq. 4.</summary>
    /// <remarks>The paper only says "a sufficiently small constant". The default, 0.001, is this library's own choice: a
    /// thousandth of the noise's standard deviation.</remarks>
    public double Sigma { get; set; } = 1e-3;

    /// <summary>Gets or sets the Euler steps N of Eq. 6 at synthesis. The paper evaluates 2, 10 and 100; the default is its
    /// middle setting, 10.</summary>
    public int SamplingSteps { get; set; } = 10;

    /// <summary>Gets or sets the length of the random segment the flow is trained on, in frames (160: Grad-TTS's 2 seconds at
    /// this frame shift). Durations always use the whole utterance.</summary>
    public int SegmentFrames { get; set; } = 160;

    /// <summary>Gets or sets the factor on the predicted durations; above 1 speaks more slowly.</summary>
    public double LengthScale { get; set; } = 1.0;

    /// <summary>Gets or sets the number of speakers. With more than one, training samples need a speaker id and synthesis needs
    /// a <see cref="TtsModelBase{T}.Voice"/>.</summary>
    /// <remarks>The paper conditions on "some speaker representation" without saying which. This library learns one vector per
    /// speaker and adds it to the text encoder's output; that is its own choice.</remarks>
    public int NumSpeakers { get; set; } = 1;

    /// <summary>Gets or sets the training step after which the flow is rectified (§3.2), or null to train without
    /// rectification.</summary>
    /// <remarks>
    /// At that step the model keeps a frozen copy of itself. From then on every training utterance is replaced by the pair of
    /// a noise sample and the spectrogram the frozen copy generates from it, with ground-truth durations. The noise is a fixed
    /// function of the utterance and <see cref="SamplingSeed"/>, so each utterance has one pair, as in Algorithm 1; the pair is
    /// computed again when needed instead of being stored. The paper doesn't say how long to train before rectifying, so
    /// there is no default.
    /// </remarks>
    public int? RectificationStartStep { get; set; }

    /// <summary>Gets or sets the Euler steps that generate the rectification pairs.</summary>
    /// <remarks>The paper doesn't state the number. The default, 100, is its most accurate evaluated setting.</remarks>
    public int RectificationSamplingSteps { get; set; } = 100;

    /// <summary>Gets or sets the seed of the training draws and of the synthesis noise.</summary>
    public int SamplingSeed { get; set; }

    /// <summary>Gets or sets the phone inventory in the order of the token ids. Needed for text input; its length must equal
    /// <see cref="TtsModelOptions.VocabSize"/>.</summary>
    /// <remarks>The paper trains on phones from a forced aligner and doesn't list them, so there is no default. The default
    /// vocabulary size of 100 is this library's own choice.</remarks>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public string[]? TextSymbols { get; set; }

    /// <summary>Gets or sets the function that turns text into phones separated by spaces. Without it, text input must already
    /// consist of such phones. It isn't saved with the model.</summary>
    [JsonIgnore]
    public Func<string, string>? TextPhonemizer { get; set; }

    /// <summary>Checks that the settings can work together.</summary>
    /// <exception cref="ArgumentException">Thrown when a setting is out of range or contradicts another one.</exception>
    public void Validate()
    {
        Positive(SampleRate, nameof(SampleRate));
        Positive(HopSize, nameof(HopSize));
        Positive(WindowSize, nameof(WindowSize));
        Positive(MelChannels, nameof(MelChannels));
        Positive(HiddenDim, nameof(HiddenDim));
        Positive(NumEncoderLayers, nameof(NumEncoderLayers));
        Positive(NumHeads, nameof(NumHeads));
        Positive(VocabSize, nameof(VocabSize));
        Positive(MaxTextLength, nameof(MaxTextLength));
        Positive(MaxMelLength, nameof(MaxMelLength));
        Positive(FeedForwardChannels, nameof(FeedForwardChannels));
        Positive(KernelSize, nameof(KernelSize));
        Positive(RelativeWindow, nameof(RelativeWindow));
        Positive(PrenetLayers, nameof(PrenetLayers));
        Positive(PrenetKernelSize, nameof(PrenetKernelSize));
        Positive(DurationPredictorChannels, nameof(DurationPredictorChannels));
        Positive(SamplingSteps, nameof(SamplingSteps));
        Positive(SegmentFrames, nameof(SegmentFrames));
        Positive(NumSpeakers, nameof(NumSpeakers));
        Positive(RectificationSamplingSteps, nameof(RectificationSamplingSteps));
        if (WindowSize > FftSize)
            throw new ArgumentException($"{nameof(WindowSize)} ({WindowSize}) must not exceed {nameof(FftSize)} ({FftSize}).");
        if (HiddenDim % NumHeads != 0)
            throw new ArgumentException($"{nameof(HiddenDim)} ({HiddenDim}) must be divisible by {nameof(NumHeads)} ({NumHeads}).");
        if (KernelSize % 2 == 0 || PrenetKernelSize % 2 == 0)
            throw new ArgumentException($"{nameof(KernelSize)} and {nameof(PrenetKernelSize)} must be odd, so that a convolution keeps the length.");
        if (EstimatorMultipliers is null || EstimatorMultipliers.Length < 1 || EstimatorMultipliers.Length > 8
            || EstimatorMultipliers[0] != 1 || EstimatorMultipliers.Any(m => m <= 0))
            throw new ArgumentException($"{nameof(EstimatorMultipliers)} needs one to eight positive values starting with 1.");
        // The U-Net normalizes groups of 8 channels and embeds the time in sine and cosine halves.
        if (EstimatorChannels < 8 || EstimatorChannels % 8 != 0)
            throw new ArgumentException($"{nameof(EstimatorChannels)} must be a positive multiple of 8.");
        if (MelChannels % FrameMultiple != 0)
            throw new ArgumentException($"{nameof(MelChannels)} ({MelChannels}) must be divisible by the U-Net's downsampling factor, {FrameMultiple}.");
        Probability(DropoutRate, nameof(DropoutRate));
        Probability(PrenetDropout, nameof(PrenetDropout));
        PositiveFinite(TimeScale, nameof(TimeScale));
        PositiveFinite(LengthScale, nameof(LengthScale));
        if (!(Sigma >= 0.0) || double.IsInfinity(Sigma))
            throw new ArgumentException($"{nameof(Sigma)} must be a finite number of at least 0.");
        if (RectificationStartStep is int start && start < 1)
            throw new ArgumentException($"{nameof(RectificationStartStep)} must be at least 1: rectification needs a trained flow. Use null to switch it off.");
        if (TextSymbols is not null)
        {
            if (TextSymbols.Length != VocabSize)
                throw new ArgumentException($"{nameof(TextSymbols)} has {TextSymbols.Length} entries but {nameof(VocabSize)} is {VocabSize}.");
            if (TextSymbols.Any(string.IsNullOrWhiteSpace) || TextSymbols.Distinct(StringComparer.Ordinal).Count() != TextSymbols.Length)
                throw new ArgumentException($"{nameof(TextSymbols)} must not contain empty or repeated entries.");
        }
    }

    /// <summary>The U-Net halves the frame axis once per resolution after the first, so it takes multiples of this.</summary>
    internal int FrameMultiple => 1 << (EstimatorMultipliers.Length - 1);

    private static void Positive(int value, string name)
    {
        if (value < 1) throw new ArgumentException($"{name} must be at least 1, got {value}.");
    }

    private static void PositiveFinite(double value, string name)
    {
        if (!(value > 0.0) || double.IsInfinity(value)) throw new ArgumentException($"{name} must be a positive number, got {value}.");
    }

    private static void Probability(double value, string name)
    {
        if (!(value >= 0.0 && value < 1.0)) throw new ArgumentException($"{name} must be at least 0 and below 1, got {value}.");
    }
}
