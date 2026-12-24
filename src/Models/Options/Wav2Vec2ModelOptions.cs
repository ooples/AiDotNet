using AiDotNet.Attributes;
using AiDotNet.Audio.SpeechRecognition;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Wav2Vec2 speech recognition models.
/// </summary>
[DimensionDivisibility(nameof(HiddenDim), nameof(NumHeads))]
[DimensionDivisibility(nameof(HiddenDim), nameof(PositionalConvGroups))]
public class Wav2Vec2ModelOptions : AudioNeuralNetworkOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="Wav2Vec2ModelOptions"/> class carrying
    /// this model's shipped defaults.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> You do not need to set any of these. They are the values this
    /// model has always used, moved here from its constructor so they can be seen and
    /// changed in one place.
    /// </para>
    /// <para>
    /// The defaults are wav2vec 2.0 BASE (Baevski et al. 2020, Table 6 / fairseq): 12 layers of width 768 with 12
    /// heads and a 3072-wide feed-forward over the 7-layer feature encoder.
    /// </para>
    /// </remarks>
    public Wav2Vec2ModelOptions()
    {
        Language = "en";
        SampleRate = 16000;
        MaxAudioLengthSeconds = 30;
        HiddenDim = 768;
        NumTransformerLayers = 12;
        NumHeads = 12;
        FfDim = 3072;
        MaxGradNorm = 0;   // The authors' recipes do not clip.
    }


    /// <summary>
    /// Gets or sets the language.
    /// </summary>
    public string? Language { get; set; }

    /// <summary>
    /// Gets or sets the recordings' sample rate in Hz. The network runs at 16 kHz; other rates are resampled to it.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(16000, Source = "Baevski et al. 2020, Sec. 4.2: 16 kHz waveforms.")]
    public int SampleRate { get; set; }

    /// <summary>
    /// Gets or sets the longest stretch <c>Transcribe</c> reads at once, in seconds. Longer recordings are read in
    /// overlapping windows of this length.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Transcribe reads recordings longer than this in windows; Predict reads its input whole. Covered by Wav2Vec2ModelPaperTests.Transcribe_ReadsLongRecordingsInWindows.")]
    public int MaxAudioLengthSeconds { get; set; }

    /// <summary>
    /// Gets or sets the hidden dim.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(768, Source = "Baevski et al. 2020, Sec. 4.2: the BASE model.")]
    public int HiddenDim { get; set; }

    /// <summary>
    /// Gets or sets the number of transformer layers; <see cref="NeuralNetworkOptions.EncoderLayerCount"/> replaces it when set.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(12, Source = "Baevski et al. 2020, Sec. 4.2: the BASE model.")]
    public int NumTransformerLayers { get; set; }

    /// <summary>
    /// Gets or sets the num heads.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(12, Source = "Baevski et al. 2020, Sec. 4.2: the BASE model.")]
    public int NumHeads { get; set; }

    /// <summary>
    /// Gets or sets the ff dim.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(3072, Source = "Baevski et al. 2020, Sec. 4.2: the BASE model.")]
    public int FfDim { get; set; }

    /// <summary>
    /// Gets or sets the groups of the convolutional relative positional embedding (16, Baevski et al. 2020, §4.2).
    /// </summary>
    /// <remarks>The convolution splits <see cref="HiddenDim"/> into this many groups, so it must divide the width.</remarks>
    [AiDotNet.Attributes.PaperDefault(16, Source = "Baevski et al. 2020, Sec. 4.2: the BASE model.")]
    public int PositionalConvGroups { get; set; } = 16;

    /// <summary>
    /// Throws if a value this model requires has been left unset or is not positive.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative.
    /// </exception>
    public void Validate()
    {
        ValidateCore();
        if (!(LearningRate > 0) || double.IsInfinity(LearningRate))
            throw new ArgumentOutOfRangeException(nameof(LearningRate), "The peak learning rate must be positive and finite.");
        if (TransformerLayers < 1) throw new ArgumentException("EncoderLayerCount must be at least 1.");
        if (FeatureEncoderDim < 1) throw new ArgumentException("FeatureEncoderDim must be at least 1.");
        Pretraining?.Validate();
        if (MaxAudioLengthSeconds < 1) throw new ArgumentException("MaxAudioLengthSeconds must be at least 1.");
        foreach (var (name, rate) in new[] { (nameof(FinalDropout), FinalDropout), (nameof(HiddenDropout), HiddenDropout), (nameof(AttentionDropout), AttentionDropout),
            (nameof(ActivationDropout), ActivationDropout), (nameof(LayerDrop), LayerDrop) })
            if (!(rate >= 0 && rate < 1)) throw new ArgumentException($"{name} must be in [0, 1).");
        if (!(MaskTimeProbability >= 0 && MaskTimeProbability <= 1)) throw new ArgumentException("MaskTimeProbability must be in [0, 1].");
        if (!(MaskFeatureProbability >= 0 && MaskFeatureProbability <= 1)) throw new ArgumentException("MaskFeatureProbability must be in [0, 1].");
    }

    /// <summary>
    /// Gets or sets whether the feature encoder uses layer norm on every layer with pre-norm "stable layer norm"
    /// Transformer layers (wav2vec 2.0 LARGE-LV60) instead of group norm on the first layer with post-norm layers
    /// (BASE).
    /// </summary>
    public bool StableLayerNorm { get; set; }

    /// <summary>Gets or sets the dropout before the CTC head (fairseq's <c>final_dropout</c>).</summary>
    [AiDotNet.Attributes.PaperDefault(0.0, Source = "The authors' base_960h.yaml (fairseq, examples/wav2vec/config/finetuning).")]
    public double FinalDropout { get; set; } = 0.0;

    /// <summary>
    /// Gets or sets whether fine-tuning leaves the convolutional feature encoder frozen (the paper: "the feature
    /// encoder is not trained during fine-tuning").
    /// </summary>
    public bool FreezeFeatureEncoder { get; set; } = true;

    /// <summary>Gets or sets the encoder dropout (fairseq's <c>dropout</c>).</summary>
    [AiDotNet.Attributes.PaperDefault(0.0, Source = "The authors' base_960h.yaml (fairseq, examples/wav2vec/config/finetuning).")]
    public double HiddenDropout { get; set; } = 0.0;

    /// <summary>Gets or sets the attention dropout.</summary>
    [AiDotNet.Attributes.PaperDefault(0.0, Source = "The authors' base_960h.yaml (fairseq, examples/wav2vec/config/finetuning).")]
    public double AttentionDropout { get; set; } = 0.0;

    /// <summary>Gets or sets the feed-forward activation dropout.</summary>
    [AiDotNet.Attributes.PaperDefault(0.1, Source = "The authors' base_960h.yaml (fairseq, examples/wav2vec/config/finetuning).")]
    public double ActivationDropout { get; set; } = 0.1;

    /// <summary>Gets or sets the probability of skipping a Transformer layer in training (LayerDrop).</summary>
    [AiDotNet.Attributes.PaperDefault(0.1, Source = "The authors' base_960h.yaml (fairseq, examples/wav2vec/config/finetuning).")]
    public double LayerDrop { get; set; } = 0.1;

    /// <summary>Gets or sets the share of frames SpecAugment masks in training, before spans overlap (fairseq's <c>mask_prob</c>, in spans of 10 frames).</summary>
    [AiDotNet.Attributes.PaperDefault(0.5, Source = "The authors' base_960h.yaml (fairseq, examples/wav2vec/config/finetuning).")]
    public double MaskTimeProbability { get; set; } = 0.5;

    /// <summary>Gets or sets the share of the encoder input's channels set to zero in training, in spans of 64 channels
    /// (fairseq's <c>mask_channel_prob</c>).</summary>
    /// <value>A probability between 0 and 1 inclusive. The default is 0.1.</value>
    /// <remarks><para><b>For Beginners:</b> Training hides groups of channels across every frame so the
    /// recognizer learns to use the remaining information. Spans may overlap. Set this to zero to turn
    /// channel masking off.</para></remarks>
    [AiDotNet.Attributes.PaperDefault(0.1, Source = "The authors' base_960h.yaml (fairseq, examples/wav2vec/config/finetuning).")]
    public double MaskFeatureProbability { get; set; } = 0.1;

    /// <summary>Gets or sets Adam's peak learning rate.</summary>
    /// <value>A positive, finite rate. The default is 0.0001.</value>
    /// <remarks><para><b>For Beginners:</b> This sets the largest step size for the built-in optimizer.
    /// Training starts at 1% of that rate, reaches the peak, then decays to 5% after the hold phase.
    /// A custom optimizer controls its own rate.</para></remarks>
    [AiDotNet.Attributes.PaperDefault(0.0001, Source = "The authors' base_960h.yaml (fairseq, examples/wav2vec/config/finetuning).")]
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Gets or sets the width of the seven feature-encoder convolutions.</summary>
    /// <value>Defaults to 512 channels per convolution.</value>
    /// <remarks><para><b>For Beginners:</b> More channels let each stage detect more sound patterns but use more memory.</para></remarks>
    [AiDotNet.Attributes.PaperDefault(512, Source = "Baevski et al. 2020, Sec. 4.2: seven blocks of 512 channels.")]
    public int FeatureEncoderDim { get; set; } = 512;

    /// <summary>Gets or sets the self-supervised pre-training settings; unset, the model learns to transcribe.</summary>
    /// <value>Defaults to <see langword="null"/> for transcription. Supply settings for self-supervised learning.</value>
    /// <remarks>
    /// <para>With these set, <c>Train</c> reads unlabeled recordings and ignores the target, <c>Predict</c> returns the
    /// encoder's representations, and the model has no transcription head. The rate, dropout and LayerDrop then come from
    /// the pre-training settings, and the feature encoder is trained.</para>
    /// <para><b>For Beginners:</b> Pre-training lets the model learn what speech sounds like from recordings nobody has
    /// written down. Leave this unset to train on recordings with their transcripts.</para>
    /// </remarks>
    public Wav2Vec2PretrainingOptions? Pretraining { get; set; }

    /// <summary>The network's depth. All of its transformer layers belong to the encoder, so both options name the same number.</summary>
    internal int TransformerLayers => EncoderLayerCount ?? NumTransformerLayers;

    internal AiDotNet.Audio.Foundations.Wav2Vec2Configuration ToConfiguration() => new()
    {
        ConvDims = Enumerable.Repeat(FeatureEncoderDim, 7).ToArray(),
        HiddenSize = HiddenDim,
        Layers = TransformerLayers,
        Heads = NumHeads,
        IntermediateSize = FfDim,
        PositionalConvGroups = PositionalConvGroups,
        LayerNormFeatureEncoder = StableLayerNorm,
        StableLayerNorm = StableLayerNorm,
        ConvBias = StableLayerNorm,
        FeatureProjectionDropout = Pretraining?.Dropout ?? 0,
        HiddenDropout = Pretraining?.Dropout ?? HiddenDropout,
        AttentionDropout = Pretraining?.Dropout ?? AttentionDropout,
        ActivationDropout = Pretraining is null ? ActivationDropout : 0,
        LayerDrop = Pretraining?.LayerDrop ?? LayerDrop,
        // The network takes fairseq's mask_prob, which is the paper's span-start rate times the span length.
        MaskTimeProbability = Pretraining is null ? MaskTimeProbability : Pretraining.MaskProbability * Pretraining.MaskLength,
        MaskTimeLength = Pretraining?.MaskLength ?? 10,
        MaskFeatureProbability = Pretraining is null ? MaskFeatureProbability : 0,
    };
}
