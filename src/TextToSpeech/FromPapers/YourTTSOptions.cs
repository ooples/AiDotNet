using System.Linq;
using AiDotNet.TextToSpeech.EndToEnd;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>Options for YourTTS (Casanova et al. 2022): VITS with speaker embeddings from a reference recording and a language
/// embedding joined to every character.</summary>
/// <remarks>
/// <para>
/// Defaults are the paper's: 10 text encoder blocks, 4-wide language embeddings that bring the text encoder from VITS's 192
/// channels to 196 (§2), 16 kHz audio (§3.2), three languages (experiment 3, §3.3), AdamW with β = (0.8, 0.99), weight decay 0.01
/// and a rate of 2e-4 decayed by 0.999875 (§3.3), and a speaker consistency weight of 9, used only for fine-tuning (§3.3). The
/// speaker encoder's sizes are those of H / ASP (Heo et al. 2020, Table 1). What the paper doesn't state keeps VITS's value;
/// the 256 character ids are our choice.
/// </para>
/// <para><b>For Beginners:</b> the defaults build the model of the paper. Set <see cref="VitsModelOptions.NumLanguages"/> to 0 for
/// one language, and turn on <see cref="UseSpeakerConsistencyLoss"/> for the last part of the training.</para>
/// </remarks>
public class YourTTSOptions : VITSOptions
{
    /// <summary>Creates the paper's configuration.</summary>
    public YourTTSOptions()
    {
        SampleRate = 16000;
        NumEncoderLayers = 10;
        NumLanguages = 3;
        LanguageEmbeddingDim = 4;
        VocabSize = 256;
    }

    /// <summary>Copies another instance.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public YourTTSOptions(YourTTSOptions other)
        : base(other)
    {
        SpeakerEncoderDim = other.SpeakerEncoderDim;
        SpeakerEncoderFilters = (int[])other.SpeakerEncoderFilters.Clone();
        UseSpeakerConsistencyLoss = other.UseSpeakerConsistencyLoss;
        SpeakerConsistencyLossWeight = other.SpeakerConsistencyLossWeight;
    }

    /// <summary>Gets or sets the width of the speaker encoder's embedding (512).</summary>
    public int SpeakerEncoderDim { get; set; } = 512;

    /// <summary>Gets or sets the channels of the speaker encoder's four residual stages (32, 64, 128, 256).</summary>
    public int[] SpeakerEncoderFilters { get; set; } = [32, 64, 128, 256];

    /// <summary>Gets or sets the same width as <see cref="SpeakerEncoderDim"/>: the speaker embedding is the encoder's.</summary>
    public override int SpeakerEmbeddingDim { get => SpeakerEncoderDim; set => SpeakerEncoderDim = value; }

    /// <summary>Gets or sets whether the generator also trains on the speaker consistency loss (Eq. 1). The paper turns it on for
    /// the last 50,000 steps of an experiment.</summary>
    public bool UseSpeakerConsistencyLoss { get; set; }

    /// <summary>Gets or sets α, the weight of the speaker consistency loss (9).</summary>
    public double SpeakerConsistencyLossWeight { get; set; } = 9.0;

    /// <summary>Checks that the settings can work together.</summary>
    /// <exception cref="ArgumentException">Thrown when a setting is out of range or contradicts another one.</exception>
    public void Validate()
    {
        Positive(SampleRate, nameof(SampleRate));
        Positive(VocabSize, nameof(VocabSize));
        Positive(HiddenDim, nameof(HiddenDim));
        Positive(NumHeads, nameof(NumHeads));
        Positive(NumEncoderLayers, nameof(NumEncoderLayers));
        Positive(SpeakerEncoderDim, nameof(SpeakerEncoderDim));
        if (NumSpeakers != 0)
            throw new ArgumentException($"{nameof(NumSpeakers)} must be 0: YourTTS takes the speaker from a recording, not from a table.");
        if (NumLanguages < 0)
            throw new ArgumentException($"{nameof(NumLanguages)} must not be negative, got {NumLanguages}.");
        if (NumLanguages > 1) Positive(LanguageEmbeddingDim, nameof(LanguageEmbeddingDim));
        int width = HiddenDim + (NumLanguages > 1 ? LanguageEmbeddingDim : 0);
        if (width % NumHeads != 0)
            throw new ArgumentException($"The text encoder is {width} wide (characters plus language), which {nameof(NumHeads)} ({NumHeads}) must divide.");
        if (SpeakerEncoderFilters is not { Length: 4 } || SpeakerEncoderFilters.Any(f => f < 8 || f % 8 != 0))
            throw new ArgumentException($"{nameof(SpeakerEncoderFilters)} needs four positive multiples of 8.");
        if (double.IsNaN(SpeakerConsistencyLossWeight) || double.IsInfinity(SpeakerConsistencyLossWeight) || SpeakerConsistencyLossWeight <= 0)
            throw new ArgumentException($"{nameof(SpeakerConsistencyLossWeight)} must be positive, got {SpeakerConsistencyLossWeight}.");
    }

    private static void Positive(int value, string name)
    {
        if (value <= 0) throw new ArgumentException($"{name} must be positive, got {value}.");
    }
}
