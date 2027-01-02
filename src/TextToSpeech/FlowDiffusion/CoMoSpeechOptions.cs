using AiDotNet.TextToSpeech.EndToEnd;

namespace AiDotNet.TextToSpeech.FlowDiffusion;

/// <summary>Options for CoMoSpeech (Ye et al. 2023): Grad-TTS's encoder with an EDM-preconditioned U-Net teacher,
/// consistency-distilled into one-step synthesis.</summary>
/// <remarks>
/// <para>
/// Defaults are the paper's TTS configuration (§3, §4.1.2) with the values it leaves to its reference implementation
/// (zhenye234/CoMoSpeech, <c>params.py</c>, <c>model/como.py</c>): Grad-TTS's encoder (width 192, 6 relative-position
/// layers, 2 heads, window 4, filter 768, kernel 3, dropout 0.1, pre-net of 3 kernel-5 convolutions) and duration
/// predictor (filter 256); Grad-TTS's U-Net (base width 64, multipliers 1, 2, 4, time embedding scale 1000) as F_θ;
/// EDM with σ_data = 0.5, ε = σ_min = 0.002, σ_max = 80, ρ = 7, training σ from ln σ ~ N(−1.2, 1.2²); 50 teacher Euler
/// steps; consistency distillation over 50 discretization points with an EMA target at μ = 0.95; Adam at 1e-4 with
/// encoder and decoder gradients each clipped to norm 1; 2-second training segments; 22.05 kHz, 1024-point STFT,
/// hop 256, 80 mel bins.
/// </para>
/// <para><b>For Beginners:</b> These options configure the CoMoSpeech model. Default values follow the original paper settings.</para>
/// </remarks>
public class CoMoSpeechOptions : EndToEndTtsOptions, IMelHistory, AiDotNet.Models.ISavedOptionsUpgrade
{
    private bool _trainedOnOlderMel;

    bool IMelHistory.TrainedOnOlderMel => _trainedOnOlderMel;

    string? AiDotNet.Models.IPendingOptionsMigration.PendingMigrationKey => _trainedOnOlderMel ? MelHistory.OlderNote : null;

    /// <summary>A file that does not name <see cref="MelMaxFrequency"/> was trained on the mel spectrogram of an older release.</summary>
    void AiDotNet.Models.ISavedOptionsUpgrade.UpgradeSaved(ICollection<string> savedNames)
    {
        if (savedNames is null) throw new ArgumentNullException(nameof(savedNames));
        _trainedOnOlderMel = !savedNames.Contains(nameof(MelMaxFrequency)) || savedNames.Contains(MelHistory.OlderNote);
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public CoMoSpeechOptions(CoMoSpeechOptions other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        FlowDim = other.FlowDim;
        DecoderDimMultipliers = (int[])other.DecoderDimMultipliers.Clone();
        TimePositionScale = other.TimePositionScale;
        EncoderKernelSize = other.EncoderKernelSize;
        RelativeWindow = other.RelativeWindow;
        PrenetLayers = other.PrenetLayers;
        PrenetKernelSize = other.PrenetKernelSize;
        PrenetDropout = other.PrenetDropout;
        DurationPredictorFilterChannels = other.DurationPredictorFilterChannels;
        SigmaData = other.SigmaData;
        SigmaMin = other.SigmaMin;
        SigmaMax = other.SigmaMax;
        Rho = other.Rho;
        LogSigmaMean = other.LogSigmaMean;
        LogSigmaStd = other.LogSigmaStd;
        TeacherSamplingSteps = other.TeacherSamplingSteps;
        DistillationSteps = other.DistillationSteps;
        EmaDecay = other.EmaDecay;
        SegmentFrames = other.SegmentFrames;
        LengthScale = other.LengthScale;
        SamplingSeed = other.SamplingSeed;
        MelMinFrequency = other.MelMinFrequency;
        MelMaxFrequency = other.MelMaxFrequency;
        _trainedOnOlderMel = other._trainedOnOlderMel;
        TextSymbols = (string[]?)other.TextSymbols?.Clone();
        TextCleaner = other.TextCleaner;
        UsePronunciationDictionary = other.UsePronunciationDictionary;
        AddBlank = other.AddBlank;
    }

    /// <summary>Creates the paper's configuration.</summary>
    public CoMoSpeechOptions()
    {
        VocabSize = 149; // the 148 symbols of NVIDIA/tacotron2 and the blank
        HiddenDim = 192;
        EncoderDim = 192;
        FilterChannels = 768;
        NumEncoderLayers = 6;
        NumHeads = 2;
        DropoutRate = 0.1;
        NumFlowSteps = 1;
        SampleRate = 22050;
        HopSize = 256;
        FftSize = 1024;
        MelChannels = 80;
        LearningRate = 1e-4;
        WeightDecay = 0.0;
    }

    /// <summary>Gets or sets the U-Net's base width (64).</summary>
    public int FlowDim { get; set; } = 64;

    /// <summary>Gets or sets the U-Net's width multipliers per resolution (1, 2, 4).</summary>
    public int[] DecoderDimMultipliers { get; set; } = { 1, 2, 4 };

    /// <summary>Gets or sets the scale of the noise level c_noise = ln σ / 4 in the sinusoidal embedding (1000).</summary>
    public double TimePositionScale { get; set; } = 1000.0;

    /// <summary>Gets or sets the encoder feed-forward and duration predictor kernel (3).</summary>
    public int EncoderKernelSize { get; set; } = 3;

    /// <summary>Gets or sets the encoder attention's maximum relative position (4).</summary>
    public int RelativeWindow { get; set; } = 4;

    /// <summary>Gets or sets the pre-net's convolutions (3).</summary>
    public int PrenetLayers { get; set; } = 3;

    /// <summary>Gets or sets the pre-net's kernel (5).</summary>
    public int PrenetKernelSize { get; set; } = 5;

    /// <summary>Gets or sets the pre-net's dropout (0.5).</summary>
    public double PrenetDropout { get; set; } = 0.5;

    /// <summary>Gets or sets the duration predictor's filter (256).</summary>
    public int DurationPredictorFilterChannels { get; set; } = 256;

    /// <summary>Gets or sets σ_data (0.5, Eq. 9).</summary>
    public double SigmaData { get; set; } = 0.5;

    /// <summary>Gets or sets ε = σ_min, the smallest noise level (0.002, Eq. 9).</summary>
    public double SigmaMin { get; set; } = 0.002;

    /// <summary>Gets or sets σ_max, the largest noise level (80).</summary>
    public double SigmaMax { get; set; } = 80.0;

    /// <summary>Gets or sets ρ of the noise-level discretization (7).</summary>
    public double Rho { get; set; } = 7.0;

    /// <summary>Gets or sets the mean of ln σ during teacher training (−1.2).</summary>
    public double LogSigmaMean { get; set; } = -1.2;

    /// <summary>Gets or sets the standard deviation of ln σ during teacher training (1.2).</summary>
    public double LogSigmaStd { get; set; } = 1.2;

    /// <summary>Gets or sets the teacher's Euler steps N at synthesis (50, Table 1).</summary>
    public int TeacherSamplingSteps { get; set; } = 50;

    /// <summary>Gets or sets the discretization points of consistency distillation (50).</summary>
    public int DistillationSteps { get; set; } = 50;

    /// <summary>Gets or sets the EMA momentum of the distillation target θ⁻ (0.95, Eq. 12).</summary>
    /// <remarks>The distillation target's own average, not the base weight average of
    /// <see cref="AiDotNet.Models.Options.ModelOptions.EmaDecay"/>, which it replaces for this model.</remarks>
    public override double EmaDecay { get; set; } = 0.95;

    internal override bool UsesBaseWeightEma => false;

    /// <summary>Gets or sets the training segment length in frames (2 seconds at 22.05 kHz / 256 = 172).</summary>
    public int SegmentFrames { get; set; } = 172;

    /// <summary>Gets or sets the duration multiplier at inference (1).</summary>
    public double LengthScale { get; set; } = 1.0;

    /// <summary>Gets or sets the seed of the training draws and the inference sample, for repeatable runs.</summary>
    public int SamplingSeed { get; set; }

    /// <summary>Gets or sets the lowest frequency of the mel bands, in Hz (0).</summary>
    public double MelMinFrequency { get; set; }

    /// <summary>Gets or sets the highest frequency of the mel bands, in Hz (8,000), at most half the sample rate.</summary>
    public double MelMaxFrequency { get; set; } = 8000;

    /// <summary>The symbols the model reads, in the order of their ids; null for the table of NVIDIA/tacotron2.
    /// <see cref="TtsModelOptions.VocabSize"/> must be their number.</summary>
    /// <remarks>A binary model file does not hold this table: set it again on the options a model is loaded with.</remarks>
    public string[]? TextSymbols { get; set; }

    /// <summary>How text is prepared before its characters are looked up (<see cref="TextCleaner.English"/>, as in the
    /// official training configuration).</summary>
    /// <remarks><b>For Beginners:</b> Choose the cleaner the model was trained with; for another language than English,
    /// usually <see cref="TextCleaner.Transliteration"/> or <see cref="TextCleaner.Basic"/>.</remarks>
    public TextCleaner TextCleaner { get; set; } = TextCleaner.English;

    /// <summary>Whether words found in the CMU Pronouncing Dictionary are read as their sounds instead of their letters
    /// (on in the official code). Sounds can also be written in the text, in braces: "{HH AH0 L OW1}".</summary>
    public bool UsePronunciationDictionary { get; set; } = true;

    /// <summary>Whether a blank symbol goes between and around the symbols of a text (on in the official configuration). Its id follows the symbol table's
    /// last, so <see cref="TtsModelOptions.VocabSize"/> is one more than the table's length. Token ids given directly are read
    /// as they are.</summary>
    public bool AddBlank { get; set; } = true;
}
